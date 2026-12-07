"""第四章：量一下工具定义到底占多少词元。

同一段对话，分别带 0、1、3、6 个工具各发一次请求，只让模型回一个词元，
看服务方报的prompt_tokens。这样量的是真实账单，不是估算。

用法：在code/book目录下加载.env再跑
    set -a && . ./.env && set +a
    python3 ch04/tool_cost.py
"""
import json
import os
import urllib.request

from agent import TOOLS

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")

MESSAGES = [
    {"role": "system", "content": "You are a coding agent working in a terminal."},
    {"role": "user", "content": "Fix the failing test."},
]


def prompt_tokens(tools):
    body = {"model": MODEL, "messages": MESSAGES, "max_tokens": 1}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + API_KEY},
    )
    with urllib.request.urlopen(req) as resp:
        data = json.load(resp)
    return data["usage"]["prompt_tokens"]


if __name__ == "__main__":
    base = prompt_tokens([])
    print(f"不带工具: {base}")
    for n in (1, 2, 3, 4, 5, 6):
        got = prompt_tokens(TOOLS[:n])
        names = " ".join(t["function"]["name"] for t in TOOLS[:n])
        print(f"{n} 个工具: {got}  (+{got - base})  {names}")
