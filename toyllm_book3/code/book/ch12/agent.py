"""第十二章：会整理上下文的Agent。

工具和第十一章一样，多了一个 `todo`：模型自己维护一份计划，每做完一条就更新。
上下文的管理在 context.py，这里只负责在合适的时候调用它。

三种策略，靠 --policy 选：
    none     什么都不做，让它一直长
    crop     旧的工具结果换成占位符
    compact  超过阈值就总结前面的对话，换成一页摘要
    compact+note  压缩的同时，把 todo 里的计划重新挂到消息末尾

用法：
    python3 agent.py "给stats.py加三个函数"
    python3 agent.py --policy compact --window 12000 "给stats.py加三个函数"
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

import context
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
MAX_ROUNDS = int(os.environ.get("MAX_ROUNDS", "20"))

PROMPT = """You are a coding agent working in a terminal.

If the user asks for a change, make it; if the user asks a question, answer it and
leave the files alone.

Read before you write. Use `read_file`: `cat` and `sed -n` through bash print the same
bytes but lose the line numbers that `str_replace` needs.

Change files with `str_replace`, one exact snippet at a time. Use `write_file` only for
files that do not exist yet.

Run the project's check command after every change. If `<project_memory>` names one, use
that; otherwise `python3 -m unittest -q`. A change you have not run is a guess.

When a task has several parts, keep the plan in `todo` and mark each part done as you
go. The list is shown to you again on every round, so it is the one place a long task
cannot forget.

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
            "name": "todo",
            "description": "Write down the plan for a multi-part task, one line per part, "
                           "with `[ ]` or `[x]` in front. Call it again with the whole list "
                           "whenever a part is finished. The list is re-shown to you every "
                           "round, and it survives context compaction.",
            "parameters": {
                "type": "object",
                "properties": {"content": {"type": "string"}},
                "required": ["content"],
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


def call_tool(cwd, name, args, state):
    if name == "todo":
        text = (args.get("content") or "").strip()
        state["note"] = text
        open(os.path.join(cwd, "TODO.md"), "w", encoding="utf-8").write(text + "\n")
        return "ok: plan saved, it will be shown to you every round"
    if name == "read_file":
        if "path" not in args:
            return "error: missing argument path"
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
        if not {"path", "content"} <= args.keys():
            return "error: missing argument path or content"
        path = os.path.join(cwd, args["path"])
        if os.path.exists(path):
            return f"error: {args['path']} already exists, use str_replace"
        os.makedirs(os.path.dirname(path) or cwd, exist_ok=True)
        open(path, "w", encoding="utf-8").write(args["content"])
        return f"ok: wrote {len(args['content'])} chars to {args['path']}"
    if name == "str_replace":
        if not {"path", "old", "new"} <= args.keys():
            return "error: missing argument path, old or new"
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
        if "command" not in args:
            return "error: missing argument command"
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
        state["summary"] = args.get("summary", "")
        return "ok"
    return f"error: unknown tool {name}"


def turn(messages, tools=None, max_tokens=None, tries=3):
    """一次请求。超时和 5xx 重试，400 这类直接抛，因为重试多少遍还是同样的错。"""
    body = {"model": MODEL, "messages": messages,
            "max_tokens": max_tokens or MAX_TOKENS}
    if tools is not False:
        body["tools"] = tools or TOOLS
    data = json.dumps(body).encode()
    for attempt in range(tries):
        req = urllib.request.Request(BASE_URL + "/chat/completions", data=data,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + API_KEY})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < tries:
                time.sleep(2 ** attempt)
                continue
            raise
        except (TimeoutError, urllib.error.URLError):
            if attempt + 1 < tries:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError("unreachable")


SUMMARY_PROMPT = """You compress a coding agent's conversation so that the agent can keep
working with less context.

Keep, in this order of importance:
1. What the user asked for, word for word, including every constraint and every "do not".
2. Which files were changed and what the change was, with the identifiers involved.
3. Which commands were run and how they ended, especially failures that have not been
   fixed yet.
4. Which decisions were made and rejected, and why.

Drop: file contents that were only read, command output that succeeded, anything the
agent already wrote into a file.

Output plain text, no headings, no bullet nesting. Under 400 words. Write in Chinese."""


def summarize(text):
    """压缩用一次单独的请求：不带工具，输出要短。

    输出额度给得比摘要本身宽得多。这个模型默认走思考模式，思考也算输出词元，
    额度卡在六百的时候，摘要会在半句话上断掉，而且断得没有报错。
    """
    data = turn([{"role": "system", "content": SUMMARY_PROMPT},
                 {"role": "user", "content": text}], tools=False, max_tokens=2000)
    choice = data["choices"][0]
    if choice.get("finish_reason") == "length":
        raise RuntimeError("摘要被截断了，调大 max_tokens")
    return choice["message"].get("content") or ""


# 官方价格页，2026-12-10 查。这里是美元，每百万词元。
PRICE = {"hit": 0.003, "miss": 0.15, "out": 0.6}   # 平常时段；高峰翻倍


def cost_of(usage):
    return round((usage["hit"] * PRICE["hit"] + usage["miss"] * PRICE["miss"]
                  + usage["completion"] * PRICE["out"]) / 1_000_000, 4)


def run(task, cwd, with_memory=True, policy="none", window=12000, max_rounds=None,
        quiet=False, summary_log=None):
    """跑一个任务，返回这一趟的账：轮数、每轮的词元、压缩和裁剪各发生了几次。"""
    messages = [{"role": "system", "content": system_prompt(cwd, with_memory)},
                {"role": "user", "content": task}]
    state = {"note": ""}
    usage = {"hit": 0, "miss": 0, "completion": 0}
    rounds, events, per_round = [], [], []
    calls, done, summary = [], False, ""
    last_prompt = 0
    t0 = time.monotonic()
    rnd = 0
    for rnd in range(1, (max_rounds or MAX_ROUNDS) + 1):
        before = len(messages)
        if policy.startswith("compact") and last_prompt > window:
            messages, replaced, text = context.compact(
                messages, summarize, keep_recent=6)
            if replaced:
                events.append({"round": rnd, "action": "compact",
                               "messages_replaced": replaced,
                               "summary_chars": len(text),
                               "tokens_before": last_prompt})
        elif policy == "crop":
            messages, saved, touched = context.crop(messages)
            if touched:
                events.append({"round": rnd, "action": "crop", "results_cropped": touched,
                               "chars_saved": saved, "tokens_before": last_prompt})

        if policy.endswith("+note"):
            # 笔记每轮临时挂在末尾，不进历史。便宜，但下一轮它的位置变了，
            # 它后面的前缀全部作废。
            outgoing = context.with_note(messages, state["note"])
        elif policy.endswith("+append"):
            # 笔记追加进历史，位置就固定了；只在内容变了的时候追加一条。
            if state["note"] and state["note"] != state.get("stored"):
                messages.append(context.note_message(state["note"]))
                state["stored"] = state["note"]
            outgoing = messages
        else:
            outgoing = messages
        t1 = time.monotonic()
        data = turn(outgoing)
        choice = data["choices"][0]
        msg = choice["message"]
        u = data.get("usage") or {}
        hit = u.get("prompt_cache_hit_tokens", 0)
        miss = u.get("prompt_cache_miss_tokens",
                     max(u.get("prompt_tokens", 0) - hit, 0))
        usage["hit"] += hit
        usage["miss"] += miss
        usage["completion"] += u.get("completion_tokens", 0)
        last_prompt = u.get("prompt_tokens", 0)
        per_round.append({"round": rnd, "prompt": last_prompt, "hit": hit,
                          "miss": miss, "completion": u.get("completion_tokens", 0),
                          "seconds": round(time.monotonic() - t1, 2),
                          "messages": before})

        text = (msg.get("content") or "").strip()
        record = {"role": "assistant", "content": msg.get("content") or "",
                  "reasoning_content": msg.get("reasoning_content") or ""}
        if msg.get("tool_calls"):
            record["tool_calls"] = msg["tool_calls"]
        messages.append(record)
        if text and not quiet:
            print(f"  [{rnd}] {text[:200]}")
        for call in msg.get("tool_calls") or []:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            result = call_tool(cwd, name, args, state)
            calls.append({"round": rnd, "name": name, "args": args, "result": result[:300]})
            if not quiet:
                shown = args.get("command") or args.get("path") or args.get("summary", "")
                print(f"  [{rnd}] {name}({shown[:100]}) -> "
                      f"{result.splitlines()[0][:90] if result else ''}")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            if name == "finish":
                done, summary = True, args.get("summary", "")
        rounds.append(rnd)
        if done:
            break
        if not msg.get("tool_calls") and choice.get("finish_reason") == "stop":
            break

    return {"task": task, "policy": policy, "window": window, "rounds": rnd,
            "calls": calls, "usage": usage, "cost": cost_of(usage),
            "per_round": per_round, "events": events, "peak_prompt": max(
                (r["prompt"] for r in per_round), default=0),
            "elapsed": round(time.monotonic() - t0, 1), "done": done,
            "summary": summary, "note": state["note"],
            "messages": len(messages)}


if __name__ == "__main__":
    argv = sys.argv[1:]
    opts = {}
    for flag in ("--policy", "--window"):
        if flag in argv:
            i = argv.index(flag)
            opts[flag[2:]] = argv[i + 1]
            del argv[i:i + 2]
    with_memory = "--no-memory" not in argv
    argv = [a for a in argv if a != "--no-memory"]
    task = " ".join(argv) or "看一下这个项目该怎么跑检查"
    rec = run(task, os.getcwd(), with_memory, policy=opts.get("policy", "none"),
              window=int(opts.get("window", 12000)))
    rec.pop("calls")
    print(json.dumps(rec, ensure_ascii=False, indent=1))
