"""第八章：窗口大小是存在哪儿的，改它的时候谁会被通知。

窗口大小不是程序的变量，是终端驱动里的一份数据，程序用 ioctl 去问。
终端模拟器被拖动的时候，它改这份数据，内核给前台进程组发 SIGWINCH。

    python3 size.py
"""
import fcntl
import os
import pty
import select
import signal
import struct
import sys
import termios
import time

CHILD = r"""
import os, shutil, signal, sys, time

def report(tag):
    cols, rows = shutil.get_terminal_size()
    print(f"<{tag}> 窗口 {cols}x{rows}", flush=True)

report("启动")
signal.signal(signal.SIGWINCH, lambda *a: report("收到 SIGWINCH"))
sys.stdout.write("\x02READY\n")
sys.stdout.flush()
while True:                                  # 什么都不做，就等信号
    time.sleep(0.05)
"""


def set_size(fd, cols, rows):
    """和终端模拟器拖动窗口时做的事一样：改驱动里那份尺寸。"""
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def spawn():
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(sys.executable, [sys.executable, "-u", "-c", CHILD])
    buf = b""
    deadline = time.monotonic() + 3
    while b"\x02READY" not in buf:
        if time.monotonic() > deadline:            # 子进程起不来就别干等
            raise RuntimeError(f"子进程没准备好，已经收到 {buf!r}")
        if select.select([fd], [], [], 0.2)[0]:
            buf += os.read(fd, 4096)
    print(buf.split(b"\x02READY")[0].decode(), end="")
    return pid, fd


def drain(fd, wait=0.4):
    time.sleep(wait)
    out = b""
    while select.select([fd], [], [], 0.15)[0]:
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        out += chunk
    return out


def main():
    pid, fd = spawn()
    for cols, rows in ((120, 40), (30, 8)):
        set_size(fd, cols, rows)
        print(f"[主端] 改成 {cols}x{rows}", end="  ")
        print(drain(fd).decode().strip())
    raw = fcntl.ioctl(fd, termios.TIOCGWINSZ, b"\0" * 8)
    rows, cols = struct.unpack("HHHH", raw)[:2]
    print(f"[主端] 驱动里记的尺寸 {cols}x{rows}")
    os.kill(pid, signal.SIGTERM)
    os.close(fd)
    os.waitpid(pid, 0)


if __name__ == "__main__":
    main()
