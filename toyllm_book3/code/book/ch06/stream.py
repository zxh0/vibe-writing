"""第六章：直接读SSE事件流，看清一个回复是怎么一点点长出来的。

三种用法：
    python3 stream.py --raw 20 "用一句话说什么是流式输出"
    python3 stream.py "用一句话说什么是流式输出"
    python3 stream.py --tools "看看当前目录有什么文件"
"""
import json
import os
import sys
import time
import urllib.request

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "512"))

TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run one shell command in the workspace and return its output.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}]


def request(messages, tools=None, max_tokens=MAX_TOKENS):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        # DeepSeek不要求这一项也带usage，OpenAI要显式开，见README
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = tools
    return urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + API_KEY},
    )


def run(messages, tools=None, max_tokens=MAX_TOKENS, raw=0, cancel_after=0):
    """读一整个流，把碎片拼回完整回复，顺便记时间。"""
    req = request(messages, tools, max_tokens)
    chunks = 0
    text = []
    calls = {}          # index -> {"id":..., "name":..., "arguments": 片段列表}
    usage = None
    finish = None
    t0 = time.monotonic()
    ttft = None         # 第一个字节里带内容的时刻
    with urllib.request.urlopen(req) as resp:
        for lane in resp:
            line = lane.decode().strip()
            if raw and chunks < raw:
                print(f"{time.monotonic() - t0:7.3f}s | {line[:110]}")
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            chunks += 1
            for choice in ev.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content")
                if piece:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    text.append(piece)
                    print(piece, end="", flush=True)
                for part in delta.get("tool_calls") or []:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    slot = calls.setdefault(part["index"], {"id": "", "name": "", "arguments": []})
                    if part.get("id"):
                        slot["id"] = part["id"]
                    if part.get("function", {}).get("name"):
                        slot["name"] = part["function"]["name"]
                    slot["arguments"].append(part.get("function", {}).get("arguments") or "")
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
            if ev.get("usage"):
                usage = ev["usage"]
            if cancel_after and chunks >= cancel_after:
                print(f"\n[client] 收到第{chunks}个chunk后主动断开")
                break
    total = time.monotonic() - t0
    return {
        "chunks": chunks, "text": "".join(text), "calls": calls,
        "usage": usage, "finish": finish, "ttft": ttft, "total": total,
    }


def report(out):
    print()
    n = len(out["text"])
    ttft = out["ttft"]
    shown = f"{ttft:.3f}s" if ttft is not None else "没等到正文"
    print(f"[stats] chunks={out['chunks']} chars={n} "
          f"finish={out['finish']} ttft={shown} total={out['total']:.3f}s")
    if out["text"] and ttft is not None:
        gen = out["total"] - out["ttft"]
        print(f"[stats] 首字之后 {gen:.3f}s 里出了 {n} 个字，"
              f"{n / gen:.1f} 字/秒")
    if out["usage"]:
        u = out["usage"]
        print(f"[usage] input {u['prompt_tokens']} output {u['completion_tokens']}")
        if out["ttft"]:
            print(f"[usage] 换算：输出 {u['completion_tokens'] / (out['total'] - out['ttft']):.1f} 词元/秒")
    else:
        print("[usage] 这个流里没有usage")
    for idx, slot in sorted(out["calls"].items()):
        args = "".join(slot["arguments"])
        print(f"[call {idx}] id={slot['id']} name={slot['name']} "
              f"分为{len(slot['arguments'])}段，拼起来是 {args}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    raw = cancel = 0
    use_tools = False
    if "--raw" in argv:
        i = argv.index("--raw")
        raw = int(argv[i + 1])
        del argv[i:i + 2]
    if "--cancel-after" in argv:
        i = argv.index("--cancel-after")
        cancel = int(argv[i + 1])
        del argv[i:i + 2]
    if "--tools" in argv:
        argv.remove("--tools")
        use_tools = True
    prompt = " ".join(argv) or "用一句话说明什么是流式输出。"
    messages = [{"role": "user", "content": prompt}]
    out = run(messages, TOOLS if use_tools else None, raw=raw, cancel_after=cancel)
    report(out)
