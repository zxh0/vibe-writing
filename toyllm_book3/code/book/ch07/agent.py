"""第七章：同一个循环，三套协议。

循环本身和第三、六章一样，唯一的差别是它不再自己拼请求、不再自己解析SSE：
这一切交给adapters.py，循环只看见Turn。

用法：
    python3 agent.py --provider chat      "Run python3 test_stats.py and fix the failing test."
    python3 agent.py --provider messages  "同样的任务"
    python3 agent.py --provider responses "同样的任务"
    OPENAI_BASE_URL=http://127.0.0.1:8765/v1 python3 agent.py --provider chat "..."   # 走本地网关
"""
import json
import os
import subprocess
import sys
import time

import adapters

PRICE_HIT = float(os.environ.get("PRICE_HIT", "0.003"))
PRICE_MISS = float(os.environ.get("PRICE_MISS", "0.15"))
PRICE_OUT = float(os.environ.get("PRICE_OUT", "0.60"))

SYSTEM = """You are a coding agent working in a terminal.
Use the bash tool to inspect and change files. One command at a time.
When the task is done, reply with a short summary and no tool call."""

# 内部形状的工具定义，三家由适配层翻译成各自的schema
TOOLS = [{
    "name": "bash",
    "description": "Run one shell command in the workspace and return its output.",
    "parameters": {"type": "object",
                   "properties": {"command": {"type": "string"}},
                   "required": ["command"]},
}]


def bash(command):
    try:
        r = subprocess.run(command, shell=True, capture_output=True,
                           text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "error: command timed out after 60 seconds"
    return f"exit code: {r.returncode}\n{r.stdout}{r.stderr}"


class Meter:
    def __init__(self):
        self.turns = self.hit = self.miss = self.out = self.think = 0

    def add(self, usage):
        self.turns += 1
        self.hit += usage["cached"]
        self.miss += max(usage["input"] - usage["cached"], 0)
        self.out += usage["output"]
        self.think += usage["thinking"]

    def report(self, provider):
        cost = (self.hit * PRICE_HIT + self.miss * PRICE_MISS
                + self.out * PRICE_OUT) / 1e6
        print(f"\n[total] {provider}: {self.turns} turns, "
              f"input {self.hit + self.miss} (cached {self.hit}), "
              f"output {self.out} (thinking {self.think}), cost {cost:.4f}")


def make_printer():
    state = {"line": False}

    def sink(kind, piece):
        if kind == "text":
            print(piece, end="", flush=True)
            state["line"] = True
        elif kind == "thinking":
            print("~", end="", flush=True)
            state["line"] = True
        elif kind == "call":
            print("·", end="", flush=True)
            state["line"] = True
    return sink


def run(provider_name, task):
    p = adapters.make(provider_name, sink=make_printer())
    p.setup(SYSTEM, TOOLS)
    meter = Meter()
    turn = p.ask(task)
    while True:
        u = turn.usage
        print(f"\n[stats] 首字 {turn.first or 0:.2f}s, 整轮 {turn.total:.2f}s, "
              f"{turn.events}个事件, {len(turn.calls)}个工具调用, "
              f"结束原因 {turn.finish}")
        print(f"[usage] 输入 {u['input']}（命中 {u['cached']}），"
              f"输出 {u['output']}（思考 {u['thinking']}）")
        meter.add(turn.usage)
        if turn.finish == "truncated":
            print("[stats] 被截断，当任务没做完处理")
            break
        if turn.finish == "error":
            print(f"[stats] 这一轮出错：{turn.error or '服务端没给原文'}")
            break
        if not turn.calls:
            break
        pairs = []
        for call in turn.calls:
            cmd = call["arguments"].get("command", "")
            print(f"\n[tool] {call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})")
            out = bash(cmd)
            print(f"[result]\n{out}")
            pairs.append((call, out))
        turn = p.tool_results(pairs)
    meter.report(provider_name)


if __name__ == "__main__":
    argv = sys.argv[1:]
    provider = "chat"
    if "--provider" in argv:
        i = argv.index("--provider")
        provider = argv[i + 1]
        del argv[i:i + 2]
    run(provider, " ".join(argv))
