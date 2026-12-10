"""第十三章：三种找代码的办法，跑同一组问题。

    python3 agent.py --mode rag "问题"
    python3 agent.py --mode search "问题"
    python3 agent.py --mode map "问题"

`rag`把切好的块按相似度取前五块，一次问完；`search`给模型
grep、glob、read_file，让它自己一轮轮找；`map`先把repo map放进
提示词，只给read_file。三种都返回同一份账：答案、轮数、词元、用时。
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import corpus
import repomap

BOOT = time.monotonic()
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
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "3000"))
MAX_ROUNDS = int(os.environ.get("MAX_ROUNDS", "8"))

PRICE = {"hit": 0.003, "miss": 0.15, "out": 0.6}

BASE = """You answer questions about a Python codebase in this repo.
This is a question to answer, not a coding task to perform: do not edit anything.
Search or read before you answer; do not guess.
End with one short paragraph: name the file as chNN/file.py, give the line
number if you have it, and quote the key line of code. If you cannot find
it, say NOT FOUND and what you tried."""


def turn(messages, tools=None, max_tokens=MAX_TOKENS, tries=3):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens}
    if tools:
        body["tools"] = tools
    data = json.dumps(body).encode()
    for attempt in range(tries):
        req = urllib.request.Request(
            BASE_URL + "/chat/completions", data=data,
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


def inside(path):
    p = (Path(corpus.ROOT) / path).resolve()
    try:
        p.relative_to(Path(corpus.ROOT).resolve())
    except ValueError:
        return None
    if p == Path(HERE).resolve() or Path(HERE).resolve() in p.parents:
        return None                             # 本章自己不在语料里
    return p


def read_file(path, offset=1, limit=300):
    p = inside(path)
    if p is None:
        return f"error: {path} is outside the corpus"
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except OSError as e:
        return f"error: {e}"
    start = max(int(offset) - 1, 0)
    part = lines[start:start + int(limit)]
    out = [f"{i + 1}\t{line[:2000]}" for i, line in enumerate(part, start)]
    more = len(lines) - (start + len(part))
    if more > 0:
        out.append(f"... {more} more lines")
    return "\n".join(out) or "(empty file)"


def grep(pattern, glob=None):
    cmd = ["rg", "-n", "--no-heading", "--color", "never", "-t", "py",
           "--max-columns", "200", "-g", "!ch13/**", "-e", pattern]
    if glob:
        cmd += ["-g", glob]
    cmd.append(".")
    try:
        p = subprocess.run(cmd, cwd=corpus.ROOT, capture_output=True,
                           text=True, timeout=30)
    except FileNotFoundError:              # 没有rg就退回grep
        cmd = ["grep", "-rn", "--include=*.py", "-E", pattern, "."]
        p = subprocess.run(cmd, cwd=corpus.ROOT, capture_output=True,
                           text=True, timeout=30)
    lines = p.stdout.splitlines()
    if not lines:
        return f"no match for {pattern!r}"
    out = lines[:100]
    if len(lines) > 100:
        out.append(f"... {len(lines) - 100} more matches")
    return "\n".join(out)


def glob(pattern):
    paths = sorted(Path(corpus.ROOT).glob(pattern),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    paths = [p for p in paths if p.is_file() and p.suffix == ".py"
             and "ch13" not in p.parts]
    if not paths:
        return f"no file matches {pattern!r}"
    out = [str(p.relative_to(corpus.ROOT)) for p in paths[:100]]
    if len(paths) > 100:
        out.append(f"... {len(paths) - 100} more files")
    return "\n".join(out)


TOOL_DEFS = [
    ("grep", "Search file contents with a regular expression. "
             "Returns matching lines as path:line:text.",
     {"pattern": {"type": "string"},
      "glob": {"type": "string", "description": "Optional file glob, e.g. 'ch12/*.py'."}},
     ["pattern"]),
    ("glob", "Find files by path pattern, newest first.",
     {"pattern": {"type": "string", "description": "e.g. 'ch12/*.py'."}},
     ["pattern"]),
    ("read_file", "Read a file from the corpus, with line numbers.",
     {"path": {"type": "string"},
      "offset": {"type": "integer", "description": "First line, 1-based."},
      "limit": {"type": "integer", "description": "How many lines, default 300."}},
     ["path"]),
]


def tool_spec(names):
    out = []
    for name, desc, props, required in TOOL_DEFS:
        if name not in names:
            continue
        out.append({"type": "function", "function": {
            "name": name, "description": desc,
            "parameters": {"type": "object", "properties": props,
                           "required": required}}})
    return out


SEARCH_TOOLS = tool_spec({"grep", "glob", "read_file"})
MAP_TOOLS = tool_spec({"read_file"})

RUN = {"read_file": read_file, "grep": grep, "glob": glob}


def call_tool(call):
    name = call["function"]["name"]
    try:
        args = json.loads(call["function"]["arguments"] or "{}")
    except json.JSONDecodeError:
        return f"error: arguments is not valid JSON: {call['function']['arguments']!r}"
    fn = RUN.get(name)
    if fn is None:
        return f"error: unknown tool {name}"
    try:
        return fn(**args)
    except TypeError as e:
        return f"error: {e}"
    except Exception as e:                 # 工具失败不该让整次运行崩掉
        return f"error: {e}"


def account(s):
    usage = s["usage"]
    return {"input": usage["input"], "hit": usage["hit"],
            "miss": usage["miss"], "output": usage["output"],
            "cost": round((usage["hit"] * PRICE["hit"]
                           + usage["miss"] * PRICE["miss"]
                           + usage["output"] * PRICE["out"]) / 1e6, 6)}


def add_usage(state, data):
    u = data.get("usage") or {}
    hit = u.get("prompt_cache_hit_tokens", 0)
    state["usage"]["hit"] += hit
    state["usage"]["miss"] += u.get("prompt_tokens", 0) - hit
    state["usage"]["input"] += u.get("prompt_tokens", 0)
    state["usage"]["output"] += u.get("completion_tokens", 0)


def one_shot(system, user, tools=None, state=None):
    data = turn([{"role": "system", "content": system},
                 {"role": "user", "content": user}], tools=tools)
    if state is not None:
        add_usage(state, data)
    return data


def run_rag(query, k=5):
    """一次请求：检索在前，模型在后。"""
    t0 = time.monotonic()
    state = {"usage": {"input": 0, "hit": 0, "miss": 0, "output": 0}, "rounds": 0}
    t1 = time.monotonic()
    hits = corpus.INDEX.search(query, k=k)
    state["search_ms"] = round((time.monotonic() - t1) * 1000, 1)
    excerpts = "\n\n".join(
        f"<excerpt path=\"{p['path']}\" line=\"{p['start']}\">\n{p['text']}\n</excerpt>"
        for _, p in hits)
    system = ("Answer only from the excerpts below. They were retrieved from a "
              "Python codebase. Name the file and quote the key line. If the "
              "answer is not in them, say NOT FOUND.\n\n" + excerpts)
    state["rounds"] = 1
    data = one_shot(system, query, state=state)
    choice = data["choices"][0]
    state["finish"] = choice.get("finish_reason")
    state["answer"] = (choice["message"].get("content") or "").strip()
    state["seconds"] = round(time.monotonic() - t0, 2)
    state["account"] = account(state)
    state["retrieved"] = [p["path"] for _, p in hits]
    state["excerpt_chars"] = sum(len(p["text"]) for _, p in hits)
    state["scores"] = [round(s, 3) for s, _ in hits]
    return state


def loop(query, system, tools, max_rounds=MAX_ROUNDS):
    t0 = time.monotonic()
    state = {"usage": {"input": 0, "hit": 0, "miss": 0, "output": 0},
             "rounds": 0, "tools": []}
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": query}]
    answer = ""
    for rnd in range(1, max_rounds + 1):
        state["rounds"] = rnd
        data = turn(messages, tools=tools)
        add_usage(state, data)
        choice = data["choices"][0]
        msg = choice["message"]
        text = (msg.get("content") or "").strip()
        calls = msg.get("tool_calls") or []
        messages.append(msg)
        if text:
            answer = text
        state["finish"] = choice.get("finish_reason")
        if not calls or choice.get("finish_reason") == "length":
            break
        for call in calls:
            name = call["function"]["name"]
            result = call_tool(call)
            state["tools"].append({"name": name,
                                   "args": call["function"]["arguments"][:200],
                                   "result": result.splitlines()[0][:160]})
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": result})
    state["answer"] = answer
    state["seconds"] = round(time.monotonic() - t0, 2)
    state["account"] = account(state)
    return state


def run_search(query, max_rounds=MAX_ROUNDS):
    return loop(query, BASE, SEARCH_TOOLS, max_rounds)


def run_map(query, max_rounds=5):
    system = BASE + "\n\nBelow is a map of the whole codebase: one line per " \
                    "file, with its top-level names. Use it to choose files, " \
                    "then read them.\n\n" + MAP_TEXT
    state = loop(query, system, MAP_TOOLS, max_rounds)
    state["map_chars"] = len(MAP_TEXT)
    return state


_t = time.monotonic()
MAP_TEXT = repomap.build()
MAP_SECONDS = time.monotonic() - _t
corpus.INDEX = corpus.Index()


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = "search"
    if "--mode" in args:
        i = args.index("--mode")
        mode = args[i + 1]
        del args[i:i + 2]
    q = " ".join(args)
    runner = {"rag": run_rag, "search": run_search, "map": run_map}[mode]
    rec = runner(q)
    rec = {"mode": mode, "q": q, **rec}
    print(json.dumps(rec, ensure_ascii=False, indent=1))
