"""第十一章：项目记忆的发现与拼装。

规矩照抄 Codex：从仓库根开始，沿每一层目录找一份指令文件，越靠近当前目录的
越靠后，拼到字节预算用完为止。每个目录只取一份，`AGENTS.override.md` 优先于
`AGENTS.md`，`AGENTS.md` 优先于 `CLAUDE.md`（别人家的仓库可能只有后者）。

用法：
    python3 memory.py .                 打印当前目录拼出来的那段
    python3 memory.py --files .         只列用了哪几个文件
    python3 memory.py --budget 2000 .   换个预算，看被截掉的样子

拼出来的这段要原样放进系统提示词，见 agent.py 的 memory_block()。
"""
import os
import subprocess
import sys

NAMES = ("AGENTS.override.md", "AGENTS.md", "CLAUDE.md")
BUDGET = 32 * 1024


def repo_root(cwd):
    """仓库根。不是 git 仓库就退化成当前目录。"""
    try:
        p = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=cwd,
                           capture_output=True, text=True, timeout=10)
    except OSError:
        return os.path.abspath(cwd)
    return p.stdout.strip() or os.path.abspath(cwd)


def dirs_between(root, cwd):
    """从 root 到 cwd 的每一层，两头都算。

    两头都要 realpath：macOS 上 `/var` 是指向 `/private/var` 的软链接，
    `git rev-parse` 给的根是后者，当前目录可能是前者，不归一化就对不上。
    """
    root, cwd = os.path.realpath(root), os.path.realpath(cwd)
    rel = os.path.relpath(cwd, root)
    dirs, cur = [root], root
    if rel != os.curdir and not rel.startswith(os.pardir):
        for part in rel.split(os.sep):
            cur = os.path.join(cur, part)
            dirs.append(cur)
    return dirs


def chain(cwd, budget=BUDGET):
    """返回 [(相对路径, 正文)]，从根到当前目录。"""
    root = repo_root(cwd)
    picked, used = [], 0
    for d in dirs_between(root, cwd):
        for name in NAMES:
            path = os.path.join(d, name)
            if not os.path.isfile(path):
                continue
            text = open(path, encoding="utf-8").read().strip()
            if not text:
                break                    # 空文件跳过，换下一个名字
            if used + len(text.encode()) > budget:
                return picked            # 预算用完，后面的不读，也不提示
            picked.append((os.path.relpath(path, root), text))
            used += len(text.encode())
            break                        # 一个目录一份，override 顶掉其余
    return picked


def render(cwd, budget=BUDGET):
    """拼成一段文本，给系统提示词用。没有记忆文件就返回空串。"""
    parts = chain(cwd, budget)
    if not parts:
        return ""
    body = "\n\n".join(f"### {path}\n{text}" for path, text in parts)
    return f"<project_memory>\n{body}\n</project_memory>"


def main():
    args = sys.argv[1:]
    budget = BUDGET
    if "--budget" in args:
        i = args.index("--budget")
        budget = int(args[i + 1])
        del args[i:i + 2]
    cwd = args[-1] if args and not args[-1].startswith("-") else "."
    picked = chain(cwd, budget)
    if "--files" in args:
        for path, text in picked:
            print(f"{len(text.encode()):>6}  {path}")
        print(f"{sum(len(t.encode()) for _, t in picked):>6}  合计")
        return
    print(render(cwd, budget) or "（没有记忆文件）")


if __name__ == "__main__":
    main()
