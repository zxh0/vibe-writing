"""第七章：思考放在哪，以及关掉思考的开关。

同一个问题，六种问法，各发一次，抄服务端报的输入和思考词元。
这一节只量“报出来的数”，不换算；结果写进 data/thinking.json。

用法：
    set -a; . ../.env; set +a; python3 thinking.py
"""
import json
import os
import urllib.error
import urllib.request

BASE = os.environ["OPENAI_BASE_URL"].rstrip("/")
KEY = os.environ["OPENAI_API_KEY"]
MODEL = os.environ.get("MODEL", "")

QUESTION = "1 加 1 等于几？只答数字。"


def post(path, body):
    headers = {"Content-Type": "application/json"}
    if path.startswith("/anthropic"):
        headers["x-api-key"] = KEY
        headers["anthropic-version"] = "2023-06-01"
    else:
        headers["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def measure(provider, extra):
    """发一次，返回 (状态码, 输入词元, 思考词元)。"""
    if provider == "chat":
        body = {"model": MODEL, "max_tokens": 300,
                "messages": [{"role": "user", "content": QUESTION}]}
        path = "/chat/completions"
    elif provider == "messages":
        body = {"model": MODEL, "max_tokens": 300,
                "messages": [{"role": "user", "content": QUESTION}]}
        path = "/anthropic/v1/messages"
    else:
        body = {"model": MODEL, "max_output_tokens": 300, "input": QUESTION}
        path = "/responses"
    body.update(extra)
    status, r = post(path, body)
    u = r.get("usage") or {}
    if provider == "chat":
        inp = u.get("prompt_tokens", 0)
        think = (u.get("completion_tokens_details") or {}).get(
            "reasoning_tokens", 0)
    elif provider == "messages":
        inp = u.get("input_tokens", 0)
        think = (u.get("output_tokens_details") or {}).get("thinking_tokens", 0)
    else:
        inp = u.get("input_tokens", 0)
        think = (u.get("output_tokens_details") or {}).get(
            "reasoning_tokens", 0)
    return status, inp, think


CASES = [
    ("chat 默认", "chat", {}),
    ("chat thinking=disabled", "chat", {"thinking": {"type": "disabled"}}),
    ("messages 默认", "messages", {}),
    ("messages thinking=off", "messages", {"thinking": {"type": "disabled"}}),
    ("messages budget=1024", "messages",
     {"thinking": {"type": "enabled", "budget_tokens": 1024}}),
    ("responses 默认", "responses", {}),
    ("responses effort=low", "responses", {"reasoning": {"effort": "low"}}),
]


def main():
    rows = []
    print(f"{'问法':24s} 状态  输入  思考")
    for label, provider, extra in CASES:
        status, inp, think = measure(provider, extra)
        rows.append({"case": label, "provider": provider, "extra": extra,
                     "status": status, "input": inp, "thinking": think})
        print(f"{label:24s} {status:4d} {inp:5d} {think:5d}")
    json.dump(rows, open("data/thinking.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
