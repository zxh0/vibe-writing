"""第七章：一个本地网关，把Chat Completions翻译成Messages。

它证明“兼容”只是线上形状：Agent只会说一种话，网关在中间翻译，
底下换成哪家模型，上面的循环一行都不用改。LiteLLM、OpenRouter干的就是这件事，
只是它们翻译得更全，还管密钥、计费、路由。

用法：
    python3 gateway.py            # 监听 127.0.0.1:8765
    # 另开一个终端：
    OPENAI_BASE_URL=http://127.0.0.1:8765/v1 python3 agent.py --provider chat "任务"

只实现这一章用得到的那部分：/v1/chat/completions，流式与非流式，
文本、思考、工具调用、用量。别的字段一概不认。
"""
import json
import os
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")
KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")
PORT = int(os.environ.get("PORT", "8765"))


def to_messages(body):
    """Chat的消息列表 → Messages的消息列表加一个顶层system。

    有个坑绕不过去：Chat里每个工具结果是一条独立的`role=tool`消息，
    一轮调三个工具就有三条；Messages要求角色交替，几条结果必须合成一条user消息，
    content里放三个`tool_result`块。不合并，第二轮的请求就是400。
    """
    system, out = "", []

    def push_user(blocks):
        if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
            out[-1]["content"].extend(blocks)      # 连续的工具结果并进上一条
        else:
            out.append({"role": "user", "content": blocks})

    for m in body["messages"]:
        role = m["role"]
        if role == "system":
            system = m["content"]
        elif role == "user":
            out.append({"role": "user", "content": m["content"]})
        elif role == "tool":
            push_user([{"type": "tool_result", "tool_use_id": m["tool_call_id"],
                        "content": m["content"]}])
        elif role == "assistant":
            blocks = []
            if m.get("reasoning_content"):
                blocks.append({"type": "thinking", "thinking": m["reasoning_content"],
                               "signature": ""})
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for call in m.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": call["id"],
                               "name": call["function"]["name"],
                               "input": json.loads(call["function"]["arguments"])})
            out.append({"role": "assistant", "content": blocks})
    return system, out


def to_anthropic(body):
    system, msgs = to_messages(body)
    tools = [{"name": t["function"]["name"],
              "description": t["function"].get("description", ""),
              "input_schema": t["function"]["parameters"]}
             for t in body.get("tools") or []]
    out = {"model": body.get("model", MODEL), "messages": msgs,
           "max_tokens": body.get("max_tokens", 1024)}
    if system:
        out["system"] = system
    if tools:
        out["tools"] = tools
    if body.get("stream"):
        out["stream"] = True
    return out


def call_upstream(body):
    req = urllib.request.Request(
        UPSTREAM + "/anthropic/v1/messages", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-api-key": KEY,
                 "anthropic-version": "2023-06-01"})
    return urllib.request.urlopen(req)


def to_chat_response(msg):
    """非流式：Messages的一整条回复 → Chat的一整条回复。"""
    text, thinking, calls = "", "", []
    for block in msg["content"]:
        if block["type"] == "text":
            text += block["text"]
        elif block["type"] == "thinking":
            thinking += block["thinking"]
        elif block["type"] == "tool_use":
            calls.append({"index": len(calls), "id": block["id"], "type": "function",
                          "function": {"name": block["name"],
                                       "arguments": json.dumps(block["input"],
                                                               ensure_ascii=False)}})
    u = msg["usage"]
    usage = {"prompt_tokens": u["input_tokens"] + u.get("cache_read_input_tokens", 0),
             "completion_tokens": u["output_tokens"],
             "total_tokens": u["input_tokens"] + u.get("cache_read_input_tokens", 0)
             + u["output_tokens"],
             "prompt_cache_hit_tokens": u.get("cache_read_input_tokens", 0)}
    message = {"role": "assistant", "content": text or None}
    if thinking:
        message["reasoning_content"] = thinking
    if calls:
        message["tool_calls"] = calls
    finish = {"end_turn": "stop", "tool_use": "tool_calls",
              "max_tokens": "length"}.get(msg["stop_reason"], "stop")
    return {"id": msg["id"], "object": "chat.completion", "model": msg["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage}


def chat_chunk(model, delta, finish=None, usage=None):
    return {"id": "chatcmpl-gw", "object": "chat.completion.chunk", "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            "usage": usage}


def relay(handler, body):
    """流式：把Messages的事件流翻译成Chat的data行，一路写到客户端。

    先连上游，连上了再回200。顺序反过来的话，上游报错时客户端已经收到200，
    只能从流里读到一句错误，比直接给个500难处理。
    """
    model = body.get("model", MODEL)
    resp = call_upstream(body)
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.end_headers()
    out = handler.wfile
    slots = 0                     # 已经开了几个工具槽
    thinking_block = None         # 当前内容块是思考还是正文

    def send(obj):
        out.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())
        out.flush()

    with resp:
        for lane in resp:
            line = lane.decode().rstrip()
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            kind = ev.get("type")
            if kind == "message_start":
                send(chat_chunk(model, {"role": "assistant", "content": None}))
            elif kind == "content_block_start":
                thinking_block = ev["content_block"]["type"] == "thinking"
                if ev["content_block"]["type"] == "tool_use":
                    send(chat_chunk(model, {"tool_calls": [{
                        "index": slots, "id": ev["content_block"]["id"],
                        "type": "function",
                        "function": {"name": ev["content_block"]["name"],
                                     "arguments": ""}}]}))
                    slots += 1
            elif kind == "content_block_delta":
                d = ev["delta"]
                if d["type"] == "text_delta":
                    send(chat_chunk(model, {"content": d["text"]}))
                elif d["type"] == "thinking_delta":
                    send(chat_chunk(model, {"reasoning_content": d["thinking"]}))
                elif d["type"] == "input_json_delta":
                    send(chat_chunk(model, {"tool_calls": [{
                        "index": slots - 1,
                        "function": {"arguments": d["partial_json"]}}]}))
            elif kind == "message_delta":
                stop = ev["delta"]["stop_reason"]
                u = ev["usage"]
                cached = u.get("cache_read_input_tokens", 0)
                usage = {"prompt_tokens": u["input_tokens"] + cached,
                         "completion_tokens": u["output_tokens"],
                         "total_tokens": u["input_tokens"] + cached + u["output_tokens"],
                         "prompt_cache_hit_tokens": cached}
                finish = {"end_turn": "stop", "tool_use": "tool_calls",
                          "max_tokens": "length"}.get(stop, "stop")
                send(chat_chunk(model, {}, finish, usage))
            elif kind == "message_stop":
                out.write(b"data: [DONE]\n\n")
                out.flush()


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.path.endswith("/chat/completions"):
            self.send_error(404, "只实现了 /v1/chat/completions")
            return
        up = to_anthropic(body)
        try:
            if body.get("stream"):
                relay(self, up)
                return
            with call_upstream(up) as resp:
                msg = json.load(resp)
        except urllib.error.HTTPError as e:      # 上游的错误原样翻给客户端
            data = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        data = json.dumps(to_chat_response(msg), ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        print("[gw]", fmt % args, file=sys.stderr)


if __name__ == "__main__":
    print(f"gateway: http://127.0.0.1:{PORT}/v1  →  {UPSTREAM}/anthropic/v1/messages")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
