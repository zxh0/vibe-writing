"""第八章：一段字节的旅程。

开一对伪终端，让一个子进程坐在里面当“程序”，我们从外面往主端写字节，
再把终端驱动吐回来的东西读出来。这样不用人按键，也能看清行规程做了什么。

    python3 flow.py echo     # 打字、退格、回车
    python3 flow.py kill     # Ctrl+W、Ctrl+U
    python3 flow.py intr     # Ctrl+C
    python3 flow.py eof      # Ctrl+D
    python3 flow.py raw      # 关掉行缓冲，同一串字节的差别
    python3 flow.py rawintr  # raw 模式下 Ctrl+C 只是一个字节
    python3 flow.py stty     # 这个终端现在的设置
"""
import os
import pty
import select
import signal
import sys
import time

CHILD = r"""
import os, signal, sys, tty
mode = sys.argv[1]
if mode == "stty":                      # 把终端驱动现在的设置原样打出来
    os.execvp("/bin/stty", ["stty", "-a"])
if mode == "raw":
    tty.setraw(0)                       # 关掉行缓冲、回显、信号键
if mode == "quiet":
    signal.signal(signal.SIGINT, signal.SIG_DFL)   # 别打 Python 的回溯
sys.stdout.write("\x02READY\n")         # 告诉父进程：我准备好了
sys.stdout.flush()
while True:
    data = os.read(0, 1024)
    if not data:                        # 读到 0 字节，说明对面关了或者按了 Ctrl+D
        break
    print("PROG", data.hex(" "), flush=True)
"""


def spawn(mode, ready=True):
    """起一个子进程坐在伪终端里，等它准备好再返回主端的文件描述符。"""
    pid, fd = pty.fork()
    if pid == 0:                            # 子进程：它的 0/1/2 都连着这个终端
        os.execvp(sys.executable, [sys.executable, "-u", "-c", CHILD, mode])
    if not ready:                           # 有些命令不打招呼，直接就跑
        return pid, fd
    buf = b""
    while b"\x02READY" not in buf:          # 等子进程把终端设成它要的样子
        if select.select([fd], [], [], 2.0)[0]:
            buf += os.read(fd, 4096)
        else:
            raise RuntimeError("子进程没准备好")
    drain(fd, 0.05)
    return pid, fd


def drain(fd, wait=0.35):
    """把终端这段时间吐出来的字节全读走。"""
    time.sleep(wait)
    out = b""
    while select.select([fd], [], [], 0.15)[0]:
        try:
            chunk = os.read(fd, 4096)
        except OSError:                     # 子进程死了，主端会报 EIO
            break
        if not chunk:
            break
        out += chunk
    return out


def step(fd, label, data, wait=0.35):
    os.write(fd, data)
    out = drain(fd, wait)
    print(f"{label:16s} {out!r}")
    return out


def demo_echo():
    print("== 打字、退格、回车 ==")
    pid, fd = spawn("cooked")
    step(fd, "[按下] abc 退格", b"abc\x7f")
    step(fd, "[按下] 回车", b"\n")
    os.close(fd)
    os.waitpid(pid, 0)


def demo_kill():
    print("== Ctrl+W 删一个词，Ctrl+U 删一整行 ==")
    pid, fd = spawn("cooked")
    step(fd, "[按下] foo bar", b"foo bar")
    step(fd, "[按下] Ctrl+W", b"\x17")
    step(fd, "[按下] 回车", b"\n")
    step(fd, "[按下] baz qux", b"baz qux")
    step(fd, "[按下] Ctrl+U", b"\x15")
    step(fd, "[按下] 回车", b"\n")
    os.close(fd)
    os.waitpid(pid, 0)


def demo_intr():
    print("== Ctrl+C ==")
    pid, fd = spawn("quiet")
    step(fd, "[按下] ab", b"ab")
    step(fd, "[按下] Ctrl+C", b"\x03")
    _, status = os.waitpid(pid, 0)
    if os.WIFSIGNALED(status):
        name = signal.Signals(os.WTERMSIG(status)).name
        print(f"{'[子进程]':16s} 被 {name} 结束，退出码 {128 + os.WTERMSIG(status)}")
    os.close(fd)


def demo_eof():
    print("== Ctrl+D：空行上是“没有更多了”，有字时是“先交出去” ==")
    pid, fd = spawn("quiet")
    step(fd, "[按下] ab", b"ab")
    step(fd, "[按下] Ctrl+D", b"\x04")
    step(fd, "[按下] Ctrl+D", b"\x04")
    _, status = os.waitpid(pid, 0)
    print(f"{'[子进程]':16s} 正常退出（read 返回 0，没有信号），状态 {status}")
    os.close(fd)


def demo_stty():
    print("== 这个终端现在的设置 ==")
    pid, fd = spawn("stty", ready=False)
    out = drain(fd, 0.5).decode() or ""
    for line in out.split("\r\n"):
        if line.strip():
            print("   " + line.strip())
    os.waitpid(pid, 0)
    os.close(fd)


def demo_rawintr():
    print("== raw 模式下 Ctrl+C 只是一个字节 ==")
    pid, fd = spawn("raw")
    step(fd, "[按下] Ctrl+C", b"\x03")
    alive = os.waitpid(pid, os.WNOHANG) == (0, 0)
    print(f"{'[子进程]':16s} {'还活着，没收到信号' if alive else '已经死了'}")
    os.close(fd)
    if alive:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)


def demo_raw():
    print("== raw 模式：同一串字节 ==")
    pid, fd = spawn("raw")
    step(fd, "[按下] abc 退格 回车", b"abc\x7f\n")
    os.close(fd)
    os.waitpid(pid, 0)


DEMOS = {"echo": demo_echo, "kill": demo_kill, "intr": demo_intr,
         "eof": demo_eof, "raw": demo_raw, "rawintr": demo_rawintr,
         "stty": demo_stty}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "echo"
    DEMOS[name]()
