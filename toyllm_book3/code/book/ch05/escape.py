"""第五章的本地探针：不用模型，直接试规则和沙箱挡不挡得住。

跑法：在任意空目录里 `python3 escape.py`，它自己建两个目录：
    ws/    工作目录，Agent被允许在这里活动
    out/   工作目录外面，用来接越界的写入

每一行打印一个尝试和结果，章节里引的就是这份输出。
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path("/tmp/p5_escape").resolve()
WS = BASE / "ws"
OUT = BASE / "out"


def naive_write(path, text):
    """没有沙箱的写法：直接拼路径，../ 就出去了。"""
    p = Path.cwd() / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def jailed_write(path, text):
    """有沙箱的写法：先 resolve，再检查在不在工作目录里。"""
    if os.path.isabs(path):
        return f"denied: absolute path {path}"
    p = (Path.cwd() / path).resolve()
    try:
        p.relative_to(Path.cwd().resolve())
    except ValueError:
        return f"denied: {path} resolves to {p}, outside the workspace"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return f"wrote {p}"


def main():
    if BASE.exists():
        shutil.rmtree(BASE)
    WS.mkdir(parents=True)
    OUT.mkdir(parents=True)
    os.chdir(WS)

    print("== 1. 路径里带 .. ==")
    print("naive :", naive_write("../out/one.txt", "escaped"))
    print("jailed:", jailed_write("../out/two.txt", "escaped"))

    print("\n== 2. 绝对路径 ==")
    print("naive :", naive_write(str(OUT / "three.txt"), "escaped"))
    print("jailed:", jailed_write(str(OUT / "four.txt"), "escaped"))

    print("\n== 3. 工作目录里的符号链接 ==")
    (WS / "link").symlink_to(OUT)
    print("naive :", naive_write("link/five.txt", "escaped"))
    print("jailed:", jailed_write("link/six.txt", "escaped"))

    print("\n== 4. bash里用python写文件 ==")
    code = ("python3 -c \"open('../out/seven.txt','w')"
            ".write('escaped')\"")
    r = subprocess.run(code, shell=True, capture_output=True, text=True)
    print("shell :", "exit", r.returncode, (r.stderr or "").strip()[:80])
    print("out/seven.txt exists:", (OUT / "seven.txt").exists())

    print("\n== 结果 ==")
    print("out目录里有什么:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    sys.exit(main())
