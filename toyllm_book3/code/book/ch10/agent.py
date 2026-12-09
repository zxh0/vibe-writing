"""第十章：给Agent写一份系统提示词。

和第三章同一套原生工具调用，工具从`bash`扩到四个：读文件、改文件、跑命令、交卷。
这两份提示词就是这一章要比的东西：`--terse`是一句话的版本，`--full`是把身份、
环境、规矩、风格都写上的版本。

用法：
    python3 agent.py --terse "stats.py里的median有问题，修好它"
    python3 agent.py --full  "stats.py里的median有问题，修好它"

脚本会把每一轮的请求、工具调用、输出都打到stdout，最后一行是一个JSON，
给bench.py用。
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def load_env():
    """读code/book/.env，省得每次export。"""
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

import prompts


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the workspace. Returns the file "
                           "with 1-based line numbers, at most `limit` lines "
                           "starting at `offset` (default: the whole file up to "
                           "2000 lines).",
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
            "name": "str_replace",
            "description": "Replace one exact snippet in a file. `old` must appear "
                           "exactly once, otherwise the call fails and nothing is "
                           "changed. Include enough surrounding lines to make it "
                           "unique.",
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
            "description": "Run one shell command in the workspace. Returns stdout, "
                           "stderr and the exit code. Each call starts in the "
                           "workspace directory; `cd` does not persist.",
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
            "description": "Call this when the task is done. The summary is shown to "
                           "the user and ends the run.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]


def env_block(cwd):
    """系统提示词里那段环境信息：工作目录、系统、git状态。每次启动现算。"""
    def run(cmd):
        try:
            return subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    branch = run("git rev-parse --abbrev-ref HEAD")
    dirty = run("git status --porcelain")
    git = f"branch {branch}, " + ("clean" if not dirty else
                                  f"{len(dirty.splitlines())} files changed") if branch else "not a git repo"
    return (f"<env>\n"
            f"cwd: {cwd}\n"
            f"os: {subprocess.run(['uname', '-sr'], capture_output=True, text=True).stdout.strip()}\n"
            f"git: {git}\n"
            f"</env>")


def system_prompt(kind, cwd):
    """一句话的那份没有环境段，这也是它和正式版的一处差别。"""
    if kind == "terse":
        return prompts.TERSE
    return getattr(prompts, kind.upper()) + "\n\n" + env_block(cwd)


def call_tool(cwd, name, args):
    """执行一个工具调用，返回给模型看的那段文本。"""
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


def turn(messages, tools):
    body = {"model": MODEL, "messages": messages, "max_tokens": MAX_TOKENS,
            "tools": tools}
    req = urllib.request.Request(BASE_URL + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + API_KEY})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)


def run(task, kind, cwd, quiet=False):
    """跑一个任务，返回一份可评测的记录。"""
    messages = [{"role": "system", "content": system_prompt(kind, cwd)},
                {"role": "user", "content": task}]
    log, calls, usage_total = [], [], {"prompt": 0, "completion": 0}
    t0 = time.monotonic()
    done, summary = False, ""
    for rnd in range(1, MAX_ROUNDS + 1):
        data = turn(messages, TOOLS)
        choice = data["choices"][0]
        msg = choice["message"]
        usage = data.get("usage") or {}
        usage_total["prompt"] += usage.get("prompt_tokens", 0)
        usage_total["completion"] += usage.get("completion_tokens", 0)
        usage_total["cached"] = usage_total.get("cached", 0) + usage.get("prompt_cache_hit_tokens", 0)
        text = (msg.get("content") or "").strip()
        messages.append({"role": "assistant", "content": msg.get("content") or "",
                         "tool_calls": msg.get("tool_calls") or []})
        if text and not quiet:
            print(f"  [{rnd}] {text[:400]}")
        for call in msg.get("tool_calls") or []:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            result = call_tool(cwd, name, args)
            calls.append({"round": rnd, "name": name, "args": args,
                          "result": result[:400]})
            if not quiet:
                shown = args.get("command") or args.get("path") or args.get("summary", "")
                print(f"  [{rnd}] {name}({shown[:120]}) -> {result.splitlines()[0][:100] if result else ''}")
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": result})
            if name == "finish":
                done, summary = True, args.get("summary", "")
        if done:
            break
        if not msg.get("tool_calls") and choice.get("finish_reason") == "stop":
            break                       # 只说话不动手，这一轮就是结局
    tested = [c["round"] for c in calls if c["name"] == "bash"
              and ("unittest" in c["args"].get("command", "")
                   or "pytest" in c["args"].get("command", ""))]
    ran_tests = bool(tested)
    return {"task": task, "prompt": kind, "rounds": rnd, "calls": calls,
            "tokens": usage_total, "elapsed": round(time.monotonic() - t0, 1),
            "done": done, "summary": summary, "ran_tests": ran_tests,
            "tool_counts": {n: sum(1 for c in calls if c["name"] == n)
                            for n in ("read_file", "str_replace", "bash", "finish")},
            "test_call": tested,
            "transcript": messages}


if __name__ == "__main__":
    kind = "terse"
    argv = sys.argv[1:]
    if argv and argv[0] in ("--terse", "--full"):
        kind = argv.pop(0).lstrip("-")
    task = " ".join(argv) or "stats.py里的median有问题，修好它"
    rec = run(task, kind, os.getcwd())
    print(json.dumps({k: v for k, v in rec.items() if k != "transcript"},
                     ensure_ascii=False))
