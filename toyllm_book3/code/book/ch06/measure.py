"""第六章的计时实验：把首字延迟和生成速度分开量。

    python3 measure.py            # 跑一轮，结果写到 data/results.json
    python3 measure.py 2          # 每个输入长度跑两遍

输入那一组只问一句话，前缀从0字加到几万字；输出那一组输入很小，只改要它写多长。
每组都记：第一个字节、第一个思考词元、第一个正文词元、最后一个chunk。
"""
import json
import os
import secrets
import sys
import time
import urllib.request

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")

FILLER = """\
流式输出把生成和显示叠在一起：模型还没说完，用户已经在读。它改变的不只是等待的
感受，也改变了程序的结构——回复不再是一个字符串，而是一串事件。程序必须边收边
判断，边收边显示，还要能在一个回复说到一半的时候决定不再听了。
"""


def pad(chars):
    """造一段指定字数的前缀。内容不重要，重要的是长度。

    开头放一个随机的记号，两次运行的前缀就不一样，不会命中服务端的缓存；
    否则第二遍的预填几乎不用算，首字延迟会凭空变短。
    """
    if not chars:
        return ""
    text = (FILLER * (chars // len(FILLER) + 1))[:chars]
    nonce = secrets.token_hex(4)
    return f"[资料编号 {nonce}]\n以下是项目背景资料，读完后回答最后的问题。\n\n" + text + "\n\n"


def stream(prompt, max_tokens):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + API_KEY},
    )
    t0 = time.monotonic()
    first_byte = first_reason = first_content = last = None
    arrivals = []       # 每个数据chunk到达的时刻，用来看服务器是不是一口气推一堆
    chunks = 0
    usage = None
    finish = None
    chars = 0
    with urllib.request.urlopen(req) as resp:
        for lane in resp:
            line = lane.decode().strip()
            if not line:
                continue
            now = time.monotonic() - t0
            if first_byte is None:
                first_byte = now
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            chunks += 1
            last = now
            arrivals.append(now)
            for choice in ev.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content") and first_reason is None:
                    first_reason = now
                piece = delta.get("content")
                if piece:
                    if first_content is None:
                        first_content = now
                    chars += len(piece)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
            if ev.get("usage"):
                usage = ev["usage"]
    return {
        "chunks": chunks, "first_byte": first_byte, "first_reason": first_reason,
        "first_content": first_content, "last": last, "chars": chars,
        "arrivals": [round(a, 4) for a in arrivals],
        "finish": finish, "usage": usage,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "output_tokens": (usage or {}).get("completion_tokens"),
        "reasoning_tokens": ((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens"),
    }


CASES_IN = [
    ("in_0", 0),
    ("in_2k", 2000),
    ("in_8k", 8000),
    ("in_32k", 32000),
]
CASES_OUT = [
    ("out_300", "写一段说明，讲清楚流式输出是什么、为什么有用，大约300字。", 2000),
    ("out_800", "写一段说明，讲清楚流式输出是什么、为什么有用，大约800字。", 2000),
]


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    rows = []
    for name, chars in CASES_IN:
        for r in range(reps):
            prompt = pad(chars) + "一句话回答：流式输出解决了什么问题？"
            row = stream(prompt, 200)
            row["case"] = name
            row["rep"] = r
            rows.append(row)
            print(f"{name} rep{r}: prompt={row['prompt_tokens']} out={row['output_tokens']} "
                  f"first_byte={row['first_byte']:.2f} first_content={row['first_content']} "
                  f"total={row['last']:.2f}")
    for name, prompt, cap in CASES_OUT:
        for r in range(reps):
            row = stream(prompt, cap)
            row["case"] = name
            row["rep"] = r
            rows.append(row)
            print(f"{name} rep{r}: prompt={row['prompt_tokens']} out={row['output_tokens']} "
                  f"first_byte={row['first_byte']:.2f} first_content={row['first_content']} "
                  f"total={row['last']:.2f}")
    with open(os.path.join(os.path.dirname(__file__), "data", "results.json"), "w") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)
    print("wrote data/results.json")


if __name__ == "__main__":
    main()
