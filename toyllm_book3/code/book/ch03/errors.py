"""第三章：五种出错的方式，看服务器和模型各自怎么反应。

不是Agent的一部分，是拿来看边界的。用法：
    python3 errors.py
每次都会真的发请求，花费可以忽略。
"""
import json
import os
import urllib.error
import urllib.request

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")

TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command in the working directory.",
        "parameters": {"type": "object",
                       "properties": {"command": {"type": "string"}},
                       "required": ["command"]},
    },
}]

BASE = [{"role": "user", "content": "Run python3 test_stats.py and tell me what it says."}]


def call(messages, **extra):
    body = {"model": MODEL, "messages": messages, "tools": TOOLS,
            "max_tokens": 80, **extra}
    req = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + API_KEY},
    )
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def assistant(arguments, name="bash", reasoning="Let me run the test."):
    msg = {"role": "assistant", "content": "",
           "tool_calls": [{"id": "call_00_x", "type": "function",
                           "function": {"name": name,
                                        "arguments": arguments}}]}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    return msg


def show(title, status, data):
    print(f"\n=== {title} ===")
    print(f"HTTP {status}")
    if status != 200:
        print(data["error"]["message"])
        return
    msg = data["choices"][0]["message"]
    print("reasoning:", (msg.get("reasoning_content") or "")[:120])
    print("content:", (msg.get("content") or "")[:120])
    for t in msg.get("tool_calls") or []:
        print("tool_call:", t["function"]["name"], t["function"]["arguments"])


def main():
    ok = [{"role": "tool", "tool_call_id": "call_00_x",
           "content": "exit code: 1\nAssertionError"}]

    # 1. 正常往返
    show("正常：一条tool消息对一条调用", *call(
        BASE + [assistant('{"command": "python3 test_stats.py"}'), *ok]))

    # 2. tool_call_id 对不上
    wrong = [{"role": "tool", "tool_call_id": "call_00_WRONG",
              "content": "exit code: 1\nAssertionError"}]
    show("tool_call_id 对不上", *call(
        BASE + [assistant('{"command": "python3 test_stats.py"}'), *wrong]))

    # 3. 缺tool消息，拿user消息顶上
    show("用user消息回工具结果", *call(
        BASE + [assistant('{"command": "python3 test_stats.py"}'),
                {"role": "user", "content": "exit code: 1\nAssertionError"}]))

    # 4. assistant消息里漏了reasoning_content
    show("漏掉reasoning_content", *call(
        BASE + [assistant('{"command": "python3 test_stats.py"}', reasoning=None), *ok]))

    # 5. 参数是半截JSON，工具名也不存在
    show("不存在的工具名", *call(
        BASE + [assistant('{"path": "stats.py"}', name="read_file"),
                {"role": "tool", "tool_call_id": "call_00_x",
                 "content": "error: no tool named 'read_file'"}]))

    show("参数是半截JSON", *call(
        BASE + [assistant('{"command": "python3 te'),
                {"role": "tool", "tool_call_id": "call_00_x",
                 "content": "error: arguments is not valid JSON"}]))


if __name__ == "__main__":
    main()
