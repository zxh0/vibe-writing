"""第八章：按键到底是什么字节。

伪终端的主端在这里扮演终端模拟器：我们喂进去的那串字节，正是模拟器在用户按
某个键时发出来的东西。子进程用 raw 模式收，收到什么就原样打出来。

    python3 keys.py            # raw 模式：一串字节原样到达
    python3 keys.py --cooked   # 行缓冲模式：方向键要等回车才交给程序
"""
import os
import pty
import select
import sys
import time

CHILD = r"""
import os, sys, tty
if sys.argv[1] == "raw":
    tty.setraw(0)
sys.stdout.write("\x02READY\n")
sys.stdout.flush()
while True:
    data = os.read(0, 1024)
    if not data:
        break
    print("PROG", data.hex(" "), flush=True)
"""

# 左边是键，右边是常见的 xterm 系模拟器为它发出的字节
KEYS = [
    ("↑",        b"\x1b[A"),
    ("↓",        b"\x1b[B"),
    ("→",        b"\x1b[C"),
    ("←",        b"\x1b[D"),
    ("Home",     b"\x1b[H"),
    ("End",      b"\x1b[F"),
    ("Delete",   b"\x1b[3~"),
    ("Page Up",  b"\x1b[5~"),
    ("F1",       b"\x1bOP"),
    ("Alt+b",    b"\x1bb"),
    ("Ctrl+←",   b"\x1b[1;5D"),
    ("Tab",      b"\x09"),
    ("回车",      b"\r"),
    ("Backspace", b"\x7f"),
    ("Esc",      b"\x1b"),
]


def spawn(mode):
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(sys.executable, [sys.executable, "-u", "-c", CHILD, mode])
    buf = b""
    while b"\x02READY" not in buf:
        buf += os.read(fd, 4096)
    time.sleep(0.1)
    while select.select([fd], [], [], 0.05)[0]:
        os.read(fd, 4096)
    return pid, fd


def drain(fd, wait=0.3):
    time.sleep(wait)
    out = b""
    while select.select([fd], [], [], 0.1)[0]:
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        out += chunk
    return out


def program_output(out):
    """程序那边的输出形如 b'PROG 1b 5b 41\r\n'，把十六进制部分抠出来。"""
    got = ""
    for line in out.decode(errors="replace").splitlines():
        if "PROG" in line:
            got += line.split("PROG", 1)[1].strip() + " "
    return got


def table():
    print("== raw 模式：一次按键的字节原样到达 ==")
    pid, fd = spawn("raw")
    for label, seq in KEYS:
        os.write(fd, seq)
        got = program_output(drain(fd, 0.25))
        print(f"{label:10s} 发出 {seq.hex(' '):18s} 程序收到 {got or '（没收到）'}")
    os.close(fd)
    os.waitpid(pid, 0)


def piled():
    """行缓冲模式：方向键不交给程序，一直压在驱动的缓冲区里，等回车一起交。"""
    print("== 行缓冲模式：按十下方向键，程序一个字节也收不到 ==")
    pid, fd = spawn("cooked")
    for _ in range(10):
        os.write(fd, b"\x1b[D")               # ← 按十次
    out = drain(fd, 0.4)
    print(f"[按下] 十次 ←      终端回显 {out!r}")
    print(f"{'[程序]':16s} 收到 {program_output(out) or '（什么都没有）'}")

    os.write(fd, b"\r")
    out = drain(fd, 0.4)
    echo = out.split(b"PROG")[0]
    print(f"[按下] 回车         终端回显 {echo!r}")
    print(f"{'[程序]':16s} 一次收到 {program_output(out)}")
    os.close(fd)
    os.waitpid(pid, 0)


def main():
    if "--cooked" in sys.argv:
        piled()
    else:
        table()


if __name__ == "__main__":
    main()
