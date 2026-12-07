"""第六章：把第二章的聊天程序改成流式，边收边显示。

和第三章同一套原生工具调用，只有一个`bash`，把别的都摘掉，好看清流本身。
每一轮记三个时刻：请求发出、第一个正文词元到达、回复结束。

用法：
    python3 agent.py "任务描述"
    python3 agent.py --no-stream "任务描述"     # 对照组，等整段生成完再显示
    python3 agent.py --cut 5 "任务描述"          # 收到第5个chunk就当用户按了Esc
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "2048"))

PRICE_HIT = float(os.environ.get("PRICE_HIT", "0"))
PRICE_MISS = float(os.environ.get("PRICE_MISS", "0"))
PRICE_OUT = float(os.environ.get("PRICE_OUT", "0"))

SYSTEM = """You are a coding agent working in a terminal.
Use the bash tool to inspect and change files. One command at a time.
When the task is done, reply with a short summary and no tool call."""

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


def body(messages, stream):
    b = {"model": MODEL, "messages": messages, "max_tokens": MAX_TOKENS,
         "tools": TOOLS}
    if stream:
        b["stream"] = True
        # 默认最后一个chunk里没有usage，要显式要
        b["stream_options"] = {"include_usage": True}
    return b


def open_stream(messages):
    req = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(body(messages, True)).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + API_KEY},
    )
    return urllib.request.urlopen(req)


def stream_turn(messages, cut_after=0):
    """一轮流式请求。边收边打印，返回这一轮拼好的回复和计时。"""
    t0 = time.monotonic()
    first = None            # 第一个正文词元的时刻
    text = []
    calls = {}              # index -> id/name/arguments
    usage = None
    finish = None
    chunks = 0
    with open_stream(messages) as resp:
        for lane in resp:
            line = lane.decode().strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            chunks += 1
            for choice in ev.get("choices") or []:
                delta = choice.get("delta") or {}
                if (delta.get("reasoning_content") or delta.get("content")
                        or delta.get("tool_calls")) and first is None:
                    first = time.monotonic() - t0
                piece = delta.get("content")
                if piece:
                    text.append(piece)
                    print(piece, end="", flush=True)
                for part in delta.get("tool_calls") or []:
                    slot = calls.setdefault(part["index"],
                                            {"id": "", "name": "", "arguments": []})
                    if part.get("id"):
                        slot["id"] = part["id"]
                    fn = part.get("function") or {}
                    if fn.get("name"):
                        slot["name"] = fn["name"]
                    slot["arguments"].append(fn.get("arguments") or "")
                    # 参数边到边能看见进度，但一个JSON要拼完才能解析
                    print("·", end="", flush=True)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
            if ev.get("usage"):
                usage = ev["usage"]
            if cut_after and chunks >= cut_after:
                print(f"\n[cut] 收到{chunks}个chunk后断开，"
                      f"已收到的正文有{len(''.join(text))}个字")
                break
    total = time.monotonic() - t0
    reply = "".join(text)
    return {"text": reply, "calls": calls, "usage": usage, "finish": finish,
            "chunks": chunks, "first": first, "total": total, "cut": bool(cut_after)}


def blocking_turn(messages):
    """对照组：一次拿到整段回复，再一起打印。"""
    t0 = time.monotonic()
    req = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(body(messages, False)).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + API_KEY},
    )
    with urllib.request.urlopen(req) as resp:
        data = json.load(resp)
    total = time.monotonic() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    calls = {}
    for i, call in enumerate(msg.get("tool_calls") or []):
        calls[i] = {"id": call["id"], "name": call["function"]["name"],
                    "arguments": [call["function"]["arguments"]]}
    print(msg.get("content") or "", end="", flush=True)
    return {"text": msg.get("content") or "", "calls": calls,
            "usage": data["usage"], "finish": choice["finish_reason"],
            "chunks": 0, "first": total, "total": total, "cut": False}


def bash(command):
    try:
        r = subprocess.run(command, shell=True, capture_output=True,
                           text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "error: command timed out after 60 seconds"
    return f"exit code: {r.returncode}\n{r.stdout}{r.stderr}"


class Meter:
    def __init__(self):
        self.turns = self.hit = self.miss = self.out = 0

    def add(self, usage):
        details = usage.get("prompt_tokens_details") or {}
        hit = usage.get("prompt_cache_hit_tokens", details.get("cached_tokens") or 0)
        self.turns += 1
        self.hit += hit
        self.miss += usage["prompt_tokens"] - hit
        self.out += usage["completion_tokens"]

    def report(self):
        cost = (self.hit * PRICE_HIT + self.miss * PRICE_MISS
                + self.out * PRICE_OUT) / 1e6
        print(f"\n[total] {self.turns} turns, "
              f"input {self.hit + self.miss} (cached {self.hit}), "
              f"output {self.out}, cost {cost:.4f}")


def agent(task, stream=True, cut_after=0):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": task}]
    meter = Meter()
    while True:
        print("\n[assistant]")
        turn = (stream_turn(messages, cut_after) if stream
                else blocking_turn(messages))
        shown = turn["first"]
        print(f"\n[stats] 首字 {shown:.2f}s，整轮 {turn['total']:.2f}s，"
              f"{turn['chunks']}个chunk")
        if turn["cut"]:
            print("[stats] 这一轮被用户中断，结果里的usage是空的")
            return None
        meter.add(turn["usage"])
        # 拼好的工具调用：参数是一段一段来的，到这里才成JSON
        ordered = [turn["calls"][i] for i in sorted(turn["calls"])]
        if ordered:
            call = ordered[0]
            args = "".join(call["arguments"])
            messages.append({"role": "assistant", "content": turn["text"] or None,
                             "tool_calls": [{"id": call["id"], "type": "function",
                                             "function": {"name": call["name"],
                                                          "arguments": args}}]})
            print(f"\n[tool] {call['name']}({args})")
            output = bash(json.loads(args)["command"])
            print(f"[result]\n{output}")
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": output})
            continue
        messages.append({"role": "assistant", "content": turn["text"]})
        meter.report()
        return turn["text"]


if __name__ == "__main__":
    argv = sys.argv[1:]
    stream = "--no-stream" not in argv
    argv = [a for a in argv if a != "--no-stream"]
    cut = 0
    if "--cut" in argv:
        i = argv.index("--cut")
        cut = int(argv[i + 1])
        del argv[i:i + 2]
    agent(" ".join(argv), stream, cut)
