"""第十一章：带项目记忆和会话存档的Agent。

工具和第十章一样：读、写、改、跑命令、交卷。多了两样东西。
一是启动时把项目记忆（`AGENTS.md` 那一串）拼进系统提示词，见 memory.py。
二是每一轮的消息边跑边追加进一个 jsonl，进程退出以后还能接上，见 Session。

用法：
    python3 agent.py "给stats.py加一个mode函数"
    python3 agent.py --no-memory "给stats.py加一个mode函数"
    python3 agent.py --resume data/session.jsonl "继续"
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

import memory

HERE = os.path.dirname(os.path.abspath(__file__))


def load_env():
    path = os.path.join(HERE, "..", ".env")
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k, v)


load_env()
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "2048"))
MAX_ROUNDS = int(os.environ.get("MAX_ROUNDS", "14"))

PROMPT = """You are a coding agent working in a terminal.

If the user asks for a change, make it; if the user asks a question, answer it and
leave the files alone.

Read before you write. Use `read_file`: `cat` and `sed -n` through bash print the same
bytes but lose the line numbers that `str_replace` needs.

Change files with `str_replace`, one exact snippet at a time. Use `write_file` only for
files that do not exist yet.

Run the project's check command after every change. If `<project_memory>` names one, use
that; otherwise `python3 -m unittest -q`. A change you have not run is a guess.

When the work is done, call `finish` with one short paragraph: what you changed, and
which command you ran to check it.

Style: no preamble, no headings, no bullet lists longer than three items."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the workspace. Returns the file with "
                           "1-based line numbers, at most `limit` lines starting at "
                           "`offset` (default: the whole file up to 2000 lines).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to the workspace."},
                    "offset": {"type": "integer", "description": "First line, 1-based."},
                    "limit": {"type": "integer", "description": "How many lines."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a new file. Fails if the file already exists; use "
                           "`str_replace` to change an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "str_replace",
            "description": "Replace one exact snippet in a file. `old` must appear exactly "
                           "once, otherwise the call fails and nothing is changed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run one shell command in the workspace. Returns stdout, stderr "
                           "and the exit code. Each call starts in the workspace directory; "
                           "`cd` does not persist.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Call this when the task is done. The summary is shown to the "
                           "user and ends the run.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]


def env_block(cwd):
    def run(cmd):
        try:
            return subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    branch = run("git rev-parse --abbrev-ref HEAD")
    dirty = run("git status --porcelain")
    if not branch:
        git = "not a git repo"
    else:
        git = f"branch {branch}, " + ("clean" if not dirty else
                                      f"{len(dirty.splitlines())} files changed")
    return (f"<env>\ncwd: {cwd}\n"
            f"os: {subprocess.run(['uname', '-sr'], capture_output=True, text=True).stdout.strip()}\n"
            f"git: {git}\n</env>")


def system_prompt(cwd, with_memory=True):
    parts = [PROMPT]
    mem = memory.render(cwd) if with_memory else ""
    if mem:
        parts.append(mem)
    parts.append(env_block(cwd))
    return "\n\n".join(parts)


class Session:
    """一行一条消息的追加日志。进程死了也只是少最后几行，不会写坏前面的。"""

    def __init__(self, path):
        self.path = path

    def add(self, msg):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")

    @staticmethod
    def load(path):
        return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]

    @staticmethod
    def repair(messages):
        """补上没拿到结果的工具调用。中断就发生在工具执行到一半的时候。

        不补的话，下一次请求会被服务端拒掉：assistant 说要调工具，后面却没有
        对应的 tool 消息。补的内容是一条错误，模型读到以后会自己重试。
        """
        last = None
        for i, m in enumerate(messages):
            if m.get("role") == "assistant" and m.get("tool_calls"):
                last = i
        if last is None:
            return messages, 0
        answered = {m.get("tool_call_id") for m in messages[last + 1:]
                    if m.get("role") == "tool"}
        missing = [c["id"] for c in messages[last]["tool_calls"] if c["id"] not in answered]
        for call_id in missing:
            messages.append({"role": "tool", "tool_call_id": call_id,
                             "content": "error: the session was interrupted here, "
                                        "this command did not finish"})
        return messages, len(missing)


def call_tool(cwd, name, args):
    if name == "read_file":
        path = os.path.join(cwd, args["path"])
        try:
            lines = open(path, encoding="utf-8").read().splitlines()
        except OSError as e:
            return f"error: {e}"
        start = max(int(args.get("offset", 1)) - 1, 0)
        limit = int(args.get("limit", 2000))
        out = [f"{i + 1}\t{line}" for i, line in enumerate(lines[start:start + limit], start)]
        more = len(lines) - (start + limit)
        if more > 0:
            out.append(f"... {more} more lines")
        return "\n".join(out) or "(empty file)"
    if name == "write_file":
        path = os.path.join(cwd, args["path"])
        if os.path.exists(path):
            return f"error: {args['path']} already exists, use str_replace"
        os.makedirs(os.path.dirname(path) or cwd, exist_ok=True)
        open(path, "w", encoding="utf-8").write(args["content"])
        return f"ok: wrote {len(args['content'])} chars to {args['path']}"
    if name == "str_replace":
        path = os.path.join(cwd, args["path"])
        try:
            text = open(path, encoding="utf-8").read()
        except OSError as e:
            return f"error: {e}"
        old, new = args["old"], args["new"]
        count = text.count(old)
        if count == 0:
            return "error: snippet not found, nothing changed"
        if count > 1:
            return f"error: snippet appears {count} times, nothing changed"
        open(path, "w", encoding="utf-8").write(text.replace(old, new, 1))
        return f"ok: replaced {len(old)} chars with {len(new)} chars in {args['path']}"
    if name == "bash":
        try:
            p = subprocess.run(args["command"], cwd=cwd, shell=True, capture_output=True,
                               text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return "error: timed out after 120s"
        out = (p.stdout + p.stderr).strip()
        if len(out) > 8000:
            out = out[:5000] + "\n...\n" + out[-2000:]
        return f"exit {p.returncode}\n{out}"
    if name == "finish":
        return "ok"
    return f"error: unknown tool {name}"


def turn(messages):
    body = {"model": MODEL, "messages": messages, "max_tokens": MAX_TOKENS,
            "tools": TOOLS}
    req = urllib.request.Request(BASE_URL + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + API_KEY})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)


def run(task, cwd, with_memory=True, session=None, resume=None, max_rounds=None,
        quiet=False):
    """跑一个任务。resume 是上次存下的 jsonl，给了就接着跑。"""
    if resume:
        messages, added = Session.repair(Session.load(resume))
        if added and not quiet:
            print(f"  [恢复] 补了 {added} 条没结果的工具调用")
        messages.append({"role": "user", "content": task})
        if session:
            session.add(messages[-1])
    else:
        messages = [{"role": "system", "content": system_prompt(cwd, with_memory)},
                    {"role": "user", "content": task}]
        if session:
            for m in messages:
                session.add(m)
    log, calls, usage_total = [], [], {"prompt": 0, "completion": 0, "cached": 0}
    t0 = time.monotonic()
    done, summary, rnd = False, "", 0
    for rnd in range(1, (max_rounds or MAX_ROUNDS) + 1):
        data = turn(messages)
        choice = data["choices"][0]
        msg = choice["message"]
        usage = data.get("usage") or {}
        usage_total["prompt"] += usage.get("prompt_tokens", 0)
        usage_total["completion"] += usage.get("completion_tokens", 0)
        usage_total["cached"] += usage.get("prompt_cache_hit_tokens", 0)
        text = (msg.get("content") or "").strip()
        # 原样存回服务端给的字段：thinking 模式下，带工具调用的 assistant 消息
        # 必须把 reasoning_content 一起带回去，忘了就 400；tool_calls 是空数组
        # 也不行，宁可不写这个键。
        record = {"role": "assistant", "content": msg.get("content") or "",
                  "reasoning_content": msg.get("reasoning_content") or ""}
        if msg.get("tool_calls"):
            record["tool_calls"] = msg["tool_calls"]
        messages.append(record)
        if session:
            session.add(record)
        if text and not quiet:
            print(f"  [{rnd}] {text[:300]}")
        for call in msg.get("tool_calls") or []:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            result = call_tool(cwd, name, args)
            calls.append({"round": rnd, "name": name, "args": args, "result": result[:400]})
            if not quiet:
                shown = args.get("command") or args.get("path") or args.get("summary", "")
                print(f"  [{rnd}] {name}({shown[:110]}) -> "
                      f"{result.splitlines()[0][:100] if result else ''}")
            tool_msg = {"role": "tool", "tool_call_id": call["id"], "content": result}
            messages.append(tool_msg)
            if session:
                session.add(tool_msg)
            if name == "finish":
                done, summary = True, args.get("summary", "")
        if done:
            break
        if not msg.get("tool_calls") and choice.get("finish_reason") == "stop":
            break
    return {"task": task, "rounds": rnd, "calls": calls, "tokens": usage_total,
            "elapsed": round(time.monotonic() - t0, 1), "done": done,
            "summary": summary, "messages": messages,
            "mem_bytes": len((memory.render(cwd) if with_memory else "").encode())}


if __name__ == "__main__":
    argv = sys.argv[1:]
    with_memory = "--no-memory" not in argv
    argv = [a for a in argv if a != "--no-memory"]
    session, resume = None, None
    if "--session" in argv:
        i = argv.index("--session")
        session = Session(argv[i + 1])
        del argv[i:i + 2]
    if "--resume" in argv:
        i = argv.index("--resume")
        resume = argv[i + 1]
        del argv[i:i + 2]
    task = " ".join(argv) or "看一下这个项目该怎么跑检查"
    rec = run(task, os.getcwd(), with_memory, session=session, resume=resume)
    print(json.dumps({k: v for k, v in rec.items() if k != "messages"},
                     ensure_ascii=False, indent=1))
