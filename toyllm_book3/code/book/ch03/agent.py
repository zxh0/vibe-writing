"""第三章：把第一章的<bash>标签换成正式的工具调用。

在第二章的基础上改了四处：
1. 请求里多一个tools，用JSON Schema描述bash这个工具；
2. 回复里不再从文本里抠命令，而是读tool_calls字段；
3. 工具结果用role="tool"的消息发回去，并带上tool_call_id；
4. 一条回复里可能有多个tool_calls，逐个执行、逐个回。

用法：在要干活的目录里运行
    python3 agent.py "任务描述"
"""
import json
import os
import subprocess
import sys
import urllib.request

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))
TRACE = os.environ.get("TRACE") == "1"

PRICE_HIT = float(os.environ.get("PRICE_HIT", "0"))    # 输入，命中缓存
PRICE_MISS = float(os.environ.get("PRICE_MISS", "0"))  # 输入，未命中缓存
PRICE_OUT = float(os.environ.get("PRICE_OUT", "0"))    # 输出

SYSTEM = """You are a coding agent working in a terminal.
The working directory is {cwd}.
Use the bash tool to run commands. Each command runs in a fresh shell,
so `cd` does not persist; combine steps with && when they must share a shell.
When the task is done, reply with a short summary and no tool call."""

TRUNCATED = ("Your last reply was cut off by the max_tokens limit. "
             "Send it again, shorter.")

# 工具定义：名字、描述、参数的JSON Schema
TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": ("Run a shell command in the working directory. "
                        "Returns the exit code, stdout and stderr. "
                        "Times out after 60 seconds."),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to run, e.g. 'ls -la'.",
                },
            },
            "required": ["command"],
        },
    },
}]


def show(title, data):
    print(f"\n>>> {title}\n" + json.dumps(data, indent=2, ensure_ascii=False))


def llm(messages):
    """把整段对话和工具定义发给模型，返回完整的响应JSON。"""
    body = {"model": MODEL, "messages": messages,
            "tools": TOOLS, "max_tokens": MAX_TOKENS}
    if TRACE:
        show("request", body)
    req = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + API_KEY},
    )
    with urllib.request.urlopen(req) as resp:
        data = json.load(resp)
    if TRACE:
        show("response", data)
    return data


def cached_tokens(usage):
    """输入里命中缓存的token数，各家的字段名不一样。"""
    if "prompt_cache_hit_tokens" in usage:  # DeepSeek
        return usage["prompt_cache_hit_tokens"]
    details = usage.get("prompt_tokens_details") or {}  # OpenAI
    return details.get("cached_tokens") or 0


class Meter:
    """累计每一轮的token用量，算出一共花了多少钱。"""

    def __init__(self):
        self.turns = 0
        self.hit = self.miss = self.out = 0

    def add(self, usage):
        hit = cached_tokens(usage)
        self.turns += 1
        self.hit += hit
        self.miss += usage["prompt_tokens"] - hit
        self.out += usage["completion_tokens"]
        print(f"\n[usage] turn {self.turns}: "
              f"input {usage['prompt_tokens']} (cached {hit}), "
              f"output {usage['completion_tokens']}")

    def cost(self):
        return (self.hit * PRICE_HIT + self.miss * PRICE_MISS
                + self.out * PRICE_OUT) / 1e6

    def report(self):
        print(f"\n[total] {self.turns} turns, "
              f"input {self.hit + self.miss} (cached {self.hit}), "
              f"output {self.out}, cost {self.cost():.4f}")


def bash(command):
    """执行一条命令，把退出码、stdout和stderr拼成一段文本。"""
    try:
        r = subprocess.run(command, shell=True, capture_output=True,
                           text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "error: command timed out after 60 seconds"
    return f"exit code: {r.returncode}\n{r.stdout}{r.stderr}"


def run_tool(call):
    """执行一个tool_call。出错时不抛异常，把错误当成结果发回给模型。"""
    name = call["function"]["name"]
    if name != "bash":
        return f"error: no tool named {name!r}. The only tool is 'bash'."
    try:
        args = json.loads(call["function"]["arguments"])
        command = args["command"]
    except json.JSONDecodeError as e:
        return (f"error: arguments is not valid JSON ({e}). "
                f"Got: {call['function']['arguments']!r}")
    except (KeyError, TypeError):
        return 'error: arguments must be an object like {"command": "ls"}.'
    if not isinstance(command, str):
        return "error: 'command' must be a string."
    return bash(command)


def agent(task):
    messages = [{"role": "system",
                 "content": SYSTEM.format(cwd=os.getcwd())},
                {"role": "user", "content": task}]
    meter = Meter()
    while True:
        data = llm(messages)
        choice = data["choices"][0]
        msg = choice["message"]
        meter.add(data["usage"])

        # 被截断时，tool_calls里的参数可能只写了一半，一个都不能执行
        if choice["finish_reason"] == "length":
            print(f"\n[assistant: truncated]\n{msg.get('content') or ''}")
            messages.append({"role": "assistant",
                             "content": msg.get("content") or ""})
            messages.append({"role": "user", "content": TRUNCATED})
            continue

        calls = msg.get("tool_calls") or []
        print(f"\n[assistant]\n{msg.get('content') or ''}")
        if not calls:  # 没有工具调用，任务结束
            meter.report()
            return msg.get("content") or ""

        # 原样存回，reasoning_content和tool_calls都要带上
        messages.append(msg)
        for call in calls:
            output = run_tool(call)
            fn = call["function"]
            print(f"\n[tool] {call['id']} {fn['name']}({fn['arguments']})")
            print(output)
            messages.append({"role": "tool",
                             "tool_call_id": call["id"],
                             "content": output})


if __name__ == "__main__":
    agent(" ".join(sys.argv[1:]))
