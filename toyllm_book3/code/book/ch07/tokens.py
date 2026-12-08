# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""第七章：用量口径的对照实验。

同一句话、同一套工具定义，用三套协议各发两轮（小工具、大工具），
把服务端**原样报出来**的数字抄下来，不经过适配层的换算。
这一节要看的就是三家自己怎么说，换算要等看清之后再做。

    set -a; . ../.env; set +a; python3 tokens.py
"""
import json
import os
import urllib.request

BASE = os.environ["OPENAI_BASE_URL"].rstrip("/")
KEY = os.environ["OPENAI_API_KEY"]
MODEL = os.environ.get("MODEL", "")

QUESTION = "用一句话说明什么是缓存。"

SMALL = [{
    "name": "bash",
    "description": "Run one shell command.",
    "parameters": {"type": "object",
                   "properties": {"command": {"type": "string"}},
                   "required": ["command"]},
}]

# 同一个工具，描述从两行撑到四十行，把“工具定义占多少输入”放大
BIG = [{
    "name": "bash",
    "description": "Run one shell command. " + "This tool runs a command in a shell. " * 40,
    "parameters": {"type": "object",
                   "properties": {"command": {"type": "string"}},
                   "required": ["command"]},
}]


def post(path, body):
    headers = {"Content-Type": "application/json"}
    if path.startswith("/anthropic"):
        headers["x-api-key"] = KEY
        headers["anthropic-version"] = "2023-06-01"
    else:
        headers["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                headers=headers)
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def ask(provider, tools):
    """发一句问话，把响应体原样拿回来。工具定义按三家各自的包法发。"""
    if provider == "chat":
        body = {"model": MODEL, "max_tokens": 200,
                "messages": [{"role": "user", "content": QUESTION}]}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        return post("/chat/completions", body)

    if provider == "messages":
        body = {"model": MODEL, "max_tokens": 200,
                "messages": [{"role": "user", "content": QUESTION}]}
        if tools:
            body["tools"] = [{"name": t["name"], "description": t["description"],
                              "input_schema": t["parameters"]} for t in tools]
        return post("/anthropic/v1/messages", body)

    body = {"model": MODEL, "max_output_tokens": 200, "input": QUESTION}
    if tools:
        body["tools"] = [{"type": "function", "name": t["name"],
                          "description": t["description"],
                          "parameters": t["parameters"]} for t in tools]
    return post("/responses", body)


def read_usage(provider, r):
    """只抄服务端给的字段，不做任何加减。"""
    u = r["usage"]
    if provider == "chat":
        cached = (u.get("prompt_cache_hit_tokens")
                  or (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        return u["prompt_tokens"], cached
    if provider == "messages":
        return u["input_tokens"], u.get("cache_read_input_tokens", 0)
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
    return u["input_tokens"], cached


def main():
    rows = []
    for provider in ("chat", "messages", "responses"):
        for label, tools in (("小工具", SMALL), ("大工具", BIG)):
            # 同一组参数连打两次：第一次把前缀写进缓存，第二次才有命中，
            # 命中与否正是这张表要看的东西
            ask(provider, tools)
            reported, cached = read_usage(provider, ask(provider, tools))
            rows.append({"provider": provider, "tools": label,
                         "reported": reported, "cached": cached})
            print(f"{provider:9s} {label:4s} 报出来={reported:4d} 命中缓存={cached:4d}")

    print("\n把命中缓存加回去，看真实输入：")
    for provider in ("chat", "messages", "responses"):
        for label in ("小工具", "大工具"):
            r = next(x for x in rows if x["provider"] == provider and x["tools"] == label)
            print(f"{provider:9s} {label:4s} {r['reported']:4d} + {r['cached']:4d}"
                  f" = {r['reported'] + r['cached']:4d}")

    with open("tokens.json", "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
