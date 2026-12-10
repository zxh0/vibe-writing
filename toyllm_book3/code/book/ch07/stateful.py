"""第七章：有状态到底兑现了什么。三个探针，原样打印，写进 data/stateful.txt。

A. 请求带 store=True，看响应里 store 是什么
A2. 第二轮只带 previous_response_id，看服务端记不记得上一轮
B. 第二轮只发工具结果加 previous_response_id，看服务端认不认
C. 同一轮改成整份回传上一轮的 output 条目，看能不能通

四个探针都走 /responses，模型和密钥还是前面那一套。

用法：
    set -a; . ../.env; set +a; python3 stateful.py
"""
import json
import os
import sys
import urllib.error
import urllib.request

BASE = os.environ["OPENAI_BASE_URL"].rstrip("/")
KEY = os.environ["OPENAI_API_KEY"]
MODEL = os.environ.get("MODEL", "")

QUESTION = "看看当前目录有什么文件，只跑一条命令。"

TOOLS = [{
    "type": "function",
    "name": "bash",
    "description": "Run one shell command in the workspace.",
    "parameters": {"type": "object",
                   "properties": {"command": {"type": "string"}},
                   "required": ["command"]},
}]

LINES = []


def say(line=""):
    print(line)
    LINES.append(line)


def post(body):
    """返回 (状态码, 响应体)。400 也把错误体读回来，不要抛出去。"""
    req = urllib.request.Request(
        BASE + "/responses", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + KEY})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def text_of(resp):
    return "".join(p.get("text", "") for item in resp.get("output", [])
                   if item.get("type") == "message"
                   for p in item.get("content", []))


def main():
    # A. store=True 会被认吗
    status, r = post({"model": MODEL, "input": QUESTION,
                      "max_output_tokens": 256, "store": True})
    say("A. store=True 先来一轮")
    say(f"{status} id={r.get('id')} store={r.get('store')}")

    # A2. previous_response_id 能不能接上普通对话
    _, m1 = post({"model": MODEL, "input": "记住这个数字：7391。只回一个字：好。",
                  "max_output_tokens": 256, "store": True})
    status, m2 = post({"model": MODEL, "input": "我刚才让你记住的数字是多少？只答数字。",
                       "previous_response_id": m1.get("id"),
                       "max_output_tokens": 2048})
    say()
    say("A2. 第一轮让模型记住 7391，第二轮用 previous_response_id 问")
    say(f"{status} {text_of(m2)!r}")

    # 先要一个真的工具调用，B 和 C 才有东西可以回
    status, first = post({"model": MODEL, "input": QUESTION,
                          "tools": TOOLS, "max_output_tokens": 256})
    calls = [item for item in first.get("output", [])
             if item.get("type") == "function_call"]
    if not calls:
        say(f"模型没有调工具，B/C 跳过：{first}")
        return
    call = calls[0]
    say()
    say(f"第一轮拿到 function_call：call_id={call['call_id']} "
        f"name={call['name']} arguments={call['arguments']}")

    # B. 只发结果，靠 previous_response_id 续
    status, b = post({"model": MODEL, "previous_response_id": first.get("id"),
                      "input": [{"type": "function_call_output",
                                 "call_id": call["call_id"],
                                 "output": "a.txt\nb.txt"}],
                      "max_output_tokens": 256})
    say()
    say("B. 只发工具结果 + previous_response_id")
    say(f"{status} {json.dumps(b, ensure_ascii=False)[:300]}")

    # C. 整份回传上一轮的 output 条目，不靠服务端记
    status, c = post({"model": MODEL, "tools": TOOLS,
                      "input": first["output"] + [
                          {"type": "function_call_output",
                           "call_id": call["call_id"],
                           "output": "a.txt\nb.txt"}],
                      "max_output_tokens": 256})
    say()
    say("C. 整份回传上一轮的 output 条目（含 reasoning），无 previous_response_id")
    say(f"{status} {text_of(c)!r}")

    with open("data/stateful.txt", "w") as f:
        f.write("\n".join(LINES) + "\n")
    json.dump({"a": r, "a2": {"first": m1, "second": m2}, "b": b, "c": c},
              open("data/stateful.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
