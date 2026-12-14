"""第一章：从外面量一量API，看首token延迟和输出速度。

对每一种提示词长度发两次一模一样的流式请求：
第一次是随机生成的新内容，缓存不可能命中；
第二次原样重发，前缀已经在服务端的KV缓存里了。
每次记下三个时间：发出请求、收到第一个token、收到最后一个token。

用法（只用标准库，任何OpenAI兼容的接口都行）：
    export OPENAI_BASE_URL=https://api.deepseek.com
    export OPENAI_API_KEY=...
    export MODEL=deepseek-flash
    python3 ttft.py
结果打印成表格，同时写到data/ttft.json。
"""
import json
import os
import random
import time
import urllib.request
from pathlib import Path

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
API_KEY = os.environ["OPENAI_API_KEY"]
MODEL = os.environ["MODEL"]
LENGTHS = [100, 1000, 4000, 16000, 64000]  # 提示词大约多少个单词
MAX_TOKENS = 200

WORDS = ("apple river stone cloud green paper window music orange "
         "silver garden bridge yellow forest letter candle market "
         "summer winter ocean pencil mirror rocket violin castle").split()


def make_prompt(n_words):
    """随机单词拼成的长文，每次调用内容都不一样，缓存不可能命中。"""
    words = " ".join(random.choice(WORDS) for _ in range(n_words))
    return (f"Here is a list of words:\n{words}\n\n"
            "Write a short story of about 150 words that uses "
            "the first ten words of the list.")


def stream(prompt):
    """发一次流式请求，返回时间点和用量。"""
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + API_KEY})
    t0 = time.perf_counter()
    first = last = None
    usage = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
    return {"ttft": first - t0, "total": last - t0, "usage": usage}


def main():
    rows = []
    print(f"{'单词数':>8} {'输入token':>10} {'命中':>8} "
          f"{'首token秒':>10} {'输出tok/s':>10}")
    for n in LENGTHS:
        prompt = make_prompt(n)
        for run in ("cold", "warm"):
            try:
                r = stream(prompt)
            except Exception as e:  # 比如超出上下文长度：记下来，接着跑
                rows.append({"words": n, "run": run, "error": repr(e)})
                print(f"{n:>8} 出错：{e!r}")
                continue
            u = r["usage"]
            out = u.get("completion_tokens", 0)
            speed = (out - 1) / (r["total"] - r["ttft"]) if out > 1 else 0
            hit = u.get("prompt_cache_hit_tokens", 0)
            rows.append({"words": n, "run": run, **r, "speed": speed})
            print(f"{n:>8} {u.get('prompt_tokens', 0):>10} {hit:>8} "
                  f"{r['ttft']:>10.2f} {speed:>10.1f}")
    out_dir = Path(__file__).parent / "data"
    out_dir.mkdir(exist_ok=True)
    meta = {"base_url": BASE_URL, "model": MODEL,
            "time": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    (out_dir / "ttft.json").write_text(
        json.dumps({"meta": meta, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
