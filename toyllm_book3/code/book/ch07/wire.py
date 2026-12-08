"""第七章：把同一轮对话分别发到两套协议上，看它们在线上长什么样。

只做一件事：原样打印请求和响应，不做整理。正文里引用的报文都来自这个脚本。

用法：
    python3 wire.py chat           # Chat Completions，非流式
    python3 wire.py messages       # Anthropic Messages，非流式
    python3 wire.py chat-stream    # Chat Completions，流式
    python3 wire.py msg-stream     # Messages，流式
    python3 wire.py chat-tools     # 带工具的一轮，模型要调 bash
    python3 wire.py msg-tools
    python3 wire.py diff           # 两套协议并排，只打差异项

环境变量和前面几章一样：OPENAI_BASE_URL、OPENAI_API_KEY、MODEL。
Messages 走同一个域名的 /anthropic 前缀，同一个密钥、同一个模型。
"""
import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")
KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")
MAX = 256

QUESTION = "用两句话说明什么是上下文窗口。"

TOOL_CHAT = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run one shell command and return its output.",
        "parameters": {"type": "object",
                       "properties": {"command": {"type": "string"}},
                       "required": ["command"]},
    },
}]

TOOL_MSG = [{
    "name": "bash",
    "description": "Run one shell command and return its output.",
    "input_schema": {"type": "object",
                     "properties": {"command": {"type": "string"}},
                     "required": ["command"]},
}]


def post(path, body, extra=None):
    headers = {"Content-Type": "application/json"}
    if path.startswith("/anthropic"):
        headers["x-api-key"] = KEY
        headers["anthropic-version"] = "2023-06-01"
    else:
        headers["Authorization"] = "Bearer " + KEY
    headers.update(extra or {})
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers=headers)
    return urllib.request.urlopen(req)


def show(label, obj):
    print(f"--- {label} ---")
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def chat_body(stream):
    b = {"model": MODEL,
         "messages": [{"role": "system", "content": "You are a coding agent."},
                      {"role": "user", "content": QUESTION}],
         "max_tokens": MAX}
    if stream:
        b["stream"] = True
        b["stream_options"] = {"include_usage": True}
    return b


def msg_body(stream):
    b = {"model": MODEL, "system": "You are a coding agent.",
         "messages": [{"role": "user", "content": QUESTION}],
         "max_tokens": MAX}
    if stream:
        b["stream"] = True
    return b


def do_chat():
    show("request", chat_body(False))
    with post("/chat/completions", chat_body(False)) as r:
        show("response", json.load(r))


def do_messages():
    show("request", msg_body(False))
    with post("/anthropic/v1/messages", msg_body(False)) as r:
        show("response", json.load(r))


def summarize(ev, name):
    """一个事件压成一行：名字加它带的载荷。"""
    if not name:                                  # Chat Completions
        ch = (ev.get("choices") or [{}])[0]
        d = ch.get("delta") or {}
        bits = []
        for k in ("reasoning_content", "content"):
            if d.get(k):
                bits.append(f"{k}={d[k]!r}")
        if d.get("tool_calls"):
            bits.append("tool_calls=" + json.dumps(d["tool_calls"], ensure_ascii=False))
        if ch.get("finish_reason"):
            bits.append(f"finish_reason={ch['finish_reason']}")
        if ev.get("usage"):
            bits.append("usage=" + json.dumps(ev["usage"], ensure_ascii=False))
        return "chunk  " + ("  ".join(bits) if bits else "(空)")
    d = ev.get("delta") or {}
    if ev["type"] == "content_block_delta":
        t = d.get("type")
        if t == "thinking_delta":
            return f"{name}  thinking_delta {d['thinking']!r}"
        if t == "text_delta":
            return f"{name}  text_delta {d['text']!r}"
        if t == "signature_delta":
            return f"{name}  signature_delta {d['signature']!r}"
        return f"{name}  {json.dumps(d, ensure_ascii=False)[:120]}"
    if ev["type"] == "content_block_start":
        return f"{name}  index={ev['index']} {json.dumps(ev['content_block'], ensure_ascii=False)}"
    if ev["type"] == "message_delta":
        return f"{name}  {json.dumps(ev, ensure_ascii=False)[:200]}"
    if ev["type"] == "message_start":
        u = ev["message"]["usage"]
        return f"{name}  usage={json.dumps(u, ensure_ascii=False)}"
    return name


def drain(path, body):
    """流式：一行一个事件，名字加载荷。"""
    t0 = time.monotonic()
    name = ""
    with post(path, body) as r:
        print(f"--- 响应头 ---\ncontent-type: {r.headers.get('content-type')}")
        for lane in r:
            line = lane.decode().rstrip()
            if not line:
                continue
            if line.startswith("event: "):
                name = line[7:]
                continue
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            t = time.monotonic() - t0
            if payload == "[DONE]":
                print(f"{t:6.3f}  [DONE]")
                break
            ev = json.loads(payload)
            print(f"{t:6.3f}  {summarize(ev, name)}")
            name = ""


def do_stream(which):
    if which == "chat":
        drain("/chat/completions", chat_body(True))
    else:
        drain("/anthropic/v1/messages", msg_body(True))


def do_tools(which):
    """带工具的一轮。只发第一轮请求，打印模型要调什么。"""
    q = "看看当前目录有什么文件，只跑一条命令。"
    if which == "chat":
        b = {"model": MODEL, "tools": TOOL_CHAT, "max_tokens": MAX,
             "messages": [{"role": "user", "content": q}]}
        show("request", b)
        with post("/chat/completions", b) as r:
            show("response", json.load(r))
    else:
        b = {"model": MODEL, "tools": TOOL_MSG, "max_tokens": MAX,
             "messages": [{"role": "user", "content": q}]}
        show("request", b)
        with post("/anthropic/v1/messages", b) as r:
            show("response", json.load(r))


def do_tool_round():
    """工具结果怎么发回去。两套协议各走一遍完整往返。"""
    q = "看看当前目录有什么文件，只跑一条命令。"
    # Chat Completions：assistant 带 tool_calls，然后一条 role=tool
    b = {"model": MODEL, "tools": TOOL_CHAT, "max_tokens": MAX,
         "messages": [{"role": "user", "content": q}]}
    with post("/chat/completions", b) as r:
        first = json.load(r)
    call = first["choices"][0]["message"]["tool_calls"][0]
    b["messages"] += [
        first["choices"][0]["message"],
        {"role": "tool", "tool_call_id": call["id"], "content": "a.txt\nb.txt"},
    ]
    show("chat: 第二轮请求的消息列表", b["messages"])
    with post("/chat/completions", b) as r:
        show("chat: 第二轮回复", json.load(r)["choices"][0]["message"])

    # Messages：assistant 带 tool_use 块，user 里放 tool_result 块
    m = {"model": MODEL, "tools": TOOL_MSG, "max_tokens": MAX,
         "messages": [{"role": "user", "content": q}]}
    with post("/anthropic/v1/messages", m) as r:
        first = json.load(r)
    uses = [c for c in first["content"] if c["type"] == "tool_use"]
    m["messages"] += [
        {"role": "assistant", "content": first["content"]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": uses[0]["id"],
             "content": "a.txt\nb.txt"}]},
    ]
    show("messages: 第二轮请求的消息列表", m["messages"])
    with post("/anthropic/v1/messages", m) as r:
        show("messages: 第二轮回复", json.load(r))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "diff"
    if cmd == "chat":
        do_chat()
    elif cmd == "messages":
        do_messages()
    elif cmd == "chat-stream":
        do_stream("chat")
    elif cmd == "msg-stream":
        do_stream("msg")
    elif cmd == "chat-tools":
        do_tools("chat")
    elif cmd == "msg-tools":
        do_tools("msg")
    elif cmd == "tool-round":
        do_tool_round()
