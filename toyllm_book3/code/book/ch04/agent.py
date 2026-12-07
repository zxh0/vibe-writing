"""第四章：把单个bash换成一整套编程工具。

在第三章的基础上加工具，循环本身没变：
1. read_file、write_file、edit、glob、grep各自有JSON Schema；
2. 每个工具自己校验参数，出错时把错误当成结果返回；
3. 输出有上限：读文件分段、命令输出留头留尾、搜索只给前若干条。

用法：在要干活的目录里运行
    python3 agent.py "任务描述"
"""
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))
TRACE = os.environ.get("TRACE") == "1"

PRICE_HIT = float(os.environ.get("PRICE_HIT", "0"))    # 输入，命中缓存
PRICE_MISS = float(os.environ.get("PRICE_MISS", "0"))  # 输入，未命中缓存
PRICE_OUT = float(os.environ.get("PRICE_OUT", "0"))    # 输出

# 每个输出都设上限：模型的上下文是按词元算钱的，长输出既贵又没用
MAX_READ_LINES = 2000        # 一次读多少行
MAX_LINE_CHARS = 2000        # 单行最多给多少字符
MAX_OUTPUT_HEAD = 8000       # 命令输出：开头留这么多字符
MAX_OUTPUT_TAIL = 4000       # 命令输出：结尾留这么多字符
MAX_GREP_LINES = 200         # 搜索最多给多少条
MAX_GLOB_FILES = 100         # 找文件最多给多少个

SYSTEM = """You are a coding agent working in a terminal.
The working directory is {cwd}.
Prefer read_file over `cat`, write_file or edit over `sed`, glob over `find`,
and grep over `grep -r`. Use bash for running tests and other commands.
Paths are relative to the working directory.
When the task is done, reply with a short summary and no tool call."""

TRUNCATED = ("Your last reply was cut off by the max_tokens limit. "
             "Send it again, shorter.")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": ("Read a text file and return it with line numbers, "
                            "so you can quote lines back in an edit. "
                            f"Reads at most {MAX_READ_LINES} lines at a time; "
                            "use offset to continue."),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File to read."},
                    "offset": {"type": "integer",
                               "description": "First line to read, 1-based."},
                    "limit": {"type": "integer",
                              "description": "How many lines to read."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": ("Create or overwrite a file with the given content. "
                            "Parent directories are created if needed. "
                            "For a small change to an existing file, use edit instead."),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File to write."},
                    "content": {"type": "string",
                                "description": "Full new content of the file."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": ("Replace one exact string in a file. old_string must "
                            "appear exactly once: include a few surrounding lines "
                            "if it is not unique. Returns an error and changes "
                            "nothing if it is missing or appears more than once."),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File to edit."},
                    "old_string": {"type": "string",
                                   "description": "Exact text to replace, whitespace included."},
                    "new_string": {"type": "string",
                                   "description": "Replacement text; empty string deletes."},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": ("Run a shell command in the working directory. "
                            "Returns the exit code, stdout and stderr. "
                            "Long output is cut: the head and the tail are kept."),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string",
                                "description": "The shell command, e.g. 'python3 test_stats.py'."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": ("Find files by name pattern, e.g. '**/*.py' or "
                            "'tests/*_test.py'. Returns paths sorted by "
                            f"modification time, newest first, at most {MAX_GLOB_FILES}."),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": ("Search file contents with a regular expression "
                            "(ripgrep syntax). Returns matching lines as "
                            "'path:line: text'. Narrow it with glob if there are "
                            f"many hits; at most {MAX_GREP_LINES} lines are returned."),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string",
                                "description": "Regular expression to search for."},
                    "glob": {"type": "string",
                             "description": "Only search files matching this glob, e.g. '*.py'."},
                },
                "required": ["pattern"],
            },
        },
    },
]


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
    """输入里命中缓存的词元数，各家的字段名不一样。"""
    if "prompt_cache_hit_tokens" in usage:  # DeepSeek
        return usage["prompt_cache_hit_tokens"]
    details = usage.get("prompt_tokens_details") or {}  # OpenAI
    return details.get("cached_tokens") or 0


class Meter:
    """累计每一轮的词元用量，算出一共花了多少钱。"""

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


# ---------- 工具实现 ----------

def clip(text, limit):
    """单行太长就截断，别让一行把上下文撑爆。"""
    if len(text) <= limit:
        return text
    return text[:limit] + f"... ({len(text) - limit} more chars)"


def read_file(path, offset=1, limit=MAX_READ_LINES):
    p = Path(path)
    if not p.exists():
        return f"error: no such file: {path}"
    if p.is_dir():
        return f"error: {path} is a directory. Use glob to list files."
    data = p.read_bytes()
    if b"\x00" in data[:4096]:
        return f"error: {path} looks like a binary file ({len(data)} bytes)."
    try:
        lines = data.decode("utf-8").splitlines()
    except UnicodeDecodeError as e:
        return f"error: {path} is not valid UTF-8 ({e})."

    offset = max(1, int(offset))
    limit = max(1, int(limit))
    chunk = lines[offset - 1:offset - 1 + limit]
    if not chunk:
        return f"error: offset {offset} is past the end ({len(lines)} lines)."

    body = "\n".join(f"{i:>6}\t{clip(line, MAX_LINE_CHARS)}"
                     for i, line in enumerate(chunk, start=offset))
    end = offset - 1 + len(chunk)
    if end < len(lines):
        body += f"\n... ({len(lines) - end} more lines; use offset={end + 1})"
    return body


def write_file(path, content):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode("utf-8")
    p.write_bytes(data)
    return f"wrote {len(data)} bytes to {path}"


def edit(path, old_string, new_string):
    p = Path(path)
    if not p.exists():
        return f"error: no such file: {path}"
    # 按字节读写：read_text 会把 CRLF 悄悄转成 LF，写回去就把整个文件
    # 的换行改了，git diff 里出现几千行改动，全是这一处替换带出来的。
    data = p.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        return f"error: {path} is not valid UTF-8 ({e})."

    n = text.count(old_string)
    if n == 0:
        return (f"error: old_string not found in {path}.\n"
                f"Read the file and copy the exact text, including indentation.")
    if n > 1:
        return (f"error: old_string appears {n} times in {path}.\n"
                f"Include more surrounding lines so it is unique.")
    p.write_bytes(text.replace(old_string, new_string, 1).encode("utf-8"))
    return f"edited {path}: replaced 1 occurrence"


def bash(command):
    """执行一条命令，把退出码、stdout和stderr拼成一段文本。"""
    try:
        r = subprocess.run(command, shell=True, capture_output=True,
                           text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "error: command timed out after 60 seconds"
    out = r.stdout + r.stderr
    if len(out) > MAX_OUTPUT_HEAD + MAX_OUTPUT_TAIL:
        cut = len(out) - MAX_OUTPUT_HEAD - MAX_OUTPUT_TAIL
        out = (out[:MAX_OUTPUT_HEAD]
               + f"\n... ({cut} chars omitted) ...\n"
               + out[-MAX_OUTPUT_TAIL:])
    return f"exit code: {r.returncode}\n{out}"


def glob(pattern):
    hits = [p for p in Path(".").glob(pattern)
            if p.is_file() and ".git/" not in str(p)]
    hits.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    if not hits:
        return f"no files match {pattern}"
    shown = hits[:MAX_GLOB_FILES]
    body = "\n".join(str(p) for p in shown)
    if len(hits) > len(shown):
        body += f"\n... ({len(hits) - len(shown)} more files)"
    return body


def grep(pattern, only_glob=None):
    """调ripgrep，不自己写搜索。它的默认输出已经是给程序读的。"""
    cmd = ["rg", "--line-number", "--no-heading", "--color", "never",
           "--max-columns", "200", "--max-columns-preview",
           "--glob", "!.git", "-e", pattern]
    if only_glob:
        cmd += ["--glob", only_glob]
    # 必须给一个路径：不给路径时，rg 发现 stdin 不是终端就去读 stdin，
    # 结果一条也搜不到，还不报错。
    cmd.append(".")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        return "error: ripgrep (rg) is not installed. Install it, or use bash with grep."
    except subprocess.TimeoutExpired:
        return "error: search timed out after 30 seconds"
    if r.returncode == 1:  # rg: 1 表示没有匹配，不是错误
        return f"no matches for {pattern!r}"
    if r.returncode not in (0, 1):
        return f"error: {r.stderr.strip()}"

    lines = r.stdout.splitlines()
    if len(lines) > MAX_GREP_LINES:
        lines = lines[:MAX_GREP_LINES] + [f"... ({len(lines) - MAX_GREP_LINES} more lines)"]
    return "\n".join(lines)


# ---------- 分派 ----------

def run_tool(call):
    """执行一个tool_call。出错时不抛异常，把错误当成结果发回给模型。"""
    name = call["function"]["name"]
    raw = call["function"]["arguments"]
    try:
        args = json.loads(raw)
    except json.JSONDecodeError as e:
        return f"error: arguments is not valid JSON ({e}). Got: {raw!r}"
    if not isinstance(args, dict):
        return f"error: arguments must be an object, got {type(args).__name__}."

    try:
        if name == "read_file":
            return read_file(args["path"], args.get("offset", 1),
                             args.get("limit", MAX_READ_LINES))
        if name == "write_file":
            return write_file(args["path"], args["content"])
        if name == "edit":
            return edit(args["path"], args["old_string"], args["new_string"])
        if name == "bash":
            return bash(args["command"])
        if name == "glob":
            return glob(args["pattern"])
        if name == "grep":
            return grep(args["pattern"], args.get("glob"))
    except KeyError as e:
        return f"error: missing argument {e} for {name}."
    except TypeError as e:
        return f"error: bad argument type for {name}: {e}"
    return f"error: no tool named {name!r}. Available: read_file, write_file, edit, bash, glob, grep."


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

        if choice["finish_reason"] == "length":
            print(f"\n[assistant: truncated]\n{msg.get('content') or ''}")
            messages.append({"role": "assistant",
                             "content": msg.get("content") or ""})
            messages.append({"role": "user", "content": TRUNCATED})
            continue

        calls = msg.get("tool_calls") or []
        print(f"\n[assistant]\n{msg.get('content') or ''}")
        if not calls:
            meter.report()
            return msg.get("content") or ""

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
