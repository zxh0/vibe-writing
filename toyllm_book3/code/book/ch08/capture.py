"""第八章：没有人的时候，怎么看到这两个程序长什么样。

把 spin.py 和 input.py 放进伪终端里跑，我们扮演用户按键，再把它吐出来的字节
喂给 screen.py 那个小模型，一帧一帧打印出来。

    python3 capture.py spin
    python3 capture.py wrong
    python3 capture.py input
"""
import os
import pty
import select
import sys
import time

from screen import Screen


def spawn(argv):
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(sys.executable, [sys.executable, "-u", *argv])
    return pid, fd


def drain(fd, wait=0.25):
    """读这段时间内到达的字节。返回 None 表示子进程已经把终端关了。"""
    time.sleep(wait)
    out = b""
    while select.select([fd], [], [], 0.1)[0]:
        try:
            chunk = os.read(fd, 4096)
        except OSError:                     # 子进程退了，主端读到的是 EIO
            return out or None              # 已经读到的别丢
        if not chunk:
            return out or None
        out += chunk
    return out


def drain_burst(fd, wait=0.02):
    """同上，但只在有字节的时候才等，用来连续录一段动画。"""
    time.sleep(wait)
    if not select.select([fd], [], [], 0.5)[0]:
        return None
    try:
        chunk = os.read(fd, 4096)
    except OSError:
        return None
    return chunk or None


def frame(screen, tag):
    """印出第一行，再在下一行用 ^ 标出光标停在哪一格。"""
    print(f"{tag:16s} |{screen.render()[0]}")
    if screen.cursor_visible:
        print(f"{'':16s} |{' ' * screen.x}^")


def capture_spin():
    print("== spin.py：五帧原地重画，屏幕上始终只有一行 ==")
    pid, fd = spawn(["spin.py", "--ticks", "5"])
    screen = Screen(40, 3)
    t0 = time.monotonic()
    while True:
        chunk = drain_burst(fd)
        if chunk is None:
            break
        screen.feed(chunk.decode(errors="replace"))
        frame(screen, f"[{time.monotonic() - t0:4.2f}s]")
    os.waitpid(pid, 0)
    left = screen.render()[0]
    print(f"{'[结束]':16s} " + ("最后一行也擦掉了，屏幕上没留东西" if not left else left))


def capture_wrong():
    print("== spin.py --wrong：每帧换一行，五帧就是五行 ==")
    pid, fd = spawn(["spin.py", "--wrong", "--ticks", "5"])
    out = b""
    while True:
        chunk = drain_burst(fd)
        if chunk is None:
            break
        out += chunk
    os.waitpid(pid, 0)
    screen = Screen(40, 6)
    screen.feed(out.decode(errors="replace"))
    for line in screen.render():
        if line:
            print(f"{'':16s} |{line}")


def capture_input():
    print("== input.py：按键一格格来，看光标怎么动 ==")
    pid, fd = spawn(["input.py"])
    screen = Screen(40, 3)
    screen.feed((drain(fd, 0.4) or b"").decode(errors="replace"))
    frame(screen, "[启动]")

    for keys, label in ((b"hello", "打字 hello"),
                        (b"\x1b[D\x1b[D", "← ←"),
                        (b"XY", "插入 XY"),
                        (b"\x1b[H", "Home"),
                        (b">> ", "再插 >>"),
                        (b"\x1b[F", "End"),
                        (b"\x7f\x7f", "退格两下"),
                        (b"\x1b[D\x1b[3~", "← 再 Delete")):
        os.write(fd, keys)
        screen.feed((drain(fd, 0.25) or b"").decode(errors="replace"))
        frame(screen, f"[{label}]")

    os.write(fd, b"\r")
    print(f"{'[回车]':16s} {(drain(fd, 0.3) or b'').decode(errors='replace').strip()}")
    os.close(fd)
    os.waitpid(pid, 0)


MODES = {"spin": capture_spin, "wrong": capture_wrong, "input": capture_input}

if __name__ == "__main__":
    MODES[sys.argv[1] if len(sys.argv) > 1 else "spin"]()
