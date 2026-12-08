"""第八章：一个能左右移动光标的输入框，不用任何库。

行缓冲模式做不到这件事：退格只能在行尾删，方向键只会被回显成一串乱码。
所以这里把终端切成 raw 模式，按键自己解释，画面自己重画。

    python3 input.py        # 打字、左右移动、Home/End、退格、回车
"""
import os
import select
import sys
import termios
import tty

PROMPT = "> "


def draw(buf, pos):
    """重画这一行：回到行首，写提示词和内容，擦掉尾巴，再把光标挪到要的位置。"""
    line = PROMPT + buf
    out = "\r" + line + "\x1b[K"
    back = len(buf) - pos                  # 光标要往左退几格
    if back:
        out += f"\x1b[{back}D"
    sys.stdout.write(out)
    sys.stdout.flush()


def read_key(fd):
    """读一个按键。方向键是 Escape 开头的多个字节，要按格式读完整。"""
    ch = os.read(fd, 1)
    if ch != b"\x1b":
        return ch
    # 单独一个 Escape 不会再有后续字节，等一下就知道
    if not select.select([fd], [], [], 0.02)[0]:
        return ch
    seq = ch + os.read(fd, 1)
    if seq[1:2] == b"[":                    # CSI：读到最后一个字节为止
        while len(seq) < 3 or not 0x40 <= seq[-1] <= 0x7E:
            seq += os.read(fd, 1)
    return seq


def read_char(fd, first):
    """一个汉字在 UTF-8 里是三个字节，看头一个字节就知道后面还差几个。"""
    b = first[0]
    if b < 0x80:
        extra = 0
    elif b & 0xE0 == 0xC0:
        extra = 1
    elif b & 0xF0 == 0xE0:
        extra = 2
    elif b & 0xF8 == 0xF0:
        extra = 3
    else:
        extra = 0
    while extra:
        first += os.read(fd, 1)
        extra -= 1
    return first


def main():
    fd = 0
    old = termios.tcgetattr(fd)
    buf, pos = "", 0
    tty.setraw(fd)                          # 关掉行缓冲、回显、Ctrl+C 的信号
    try:
        draw(buf, pos)
        while True:
            key = read_key(fd)
            if key in (b"\r", b"\n"):       # 回车：把光标挪到行尾再换行
                sys.stdout.write(f"\x1b[{len(buf) - pos}D")
                sys.stdout.write("\r\n")
                sys.stdout.flush()
                print(f"提交：{buf}")
                break
            if key in (b"\x1b", b"\x03", b"\x04"):     # Esc / Ctrl+C / Ctrl+D
                sys.stdout.write("\r\n")
                sys.stdout.flush()
                break
            if key in (b"\x7f", b"\x08"):   # 退格：删光标左边那个字
                if pos > 0:
                    buf = buf[:pos - 1] + buf[pos:]
                    pos -= 1
            elif key == b"\x1b[3~":         # Delete：删光标下面那个字
                buf = buf[:pos] + buf[pos + 1:]
            elif key == b"\x1b[D":          # ←
                pos = max(0, pos - 1)
            elif key == b"\x1b[C":          # →
                pos = min(len(buf), pos + 1)
            elif key in (b"\x1b[H", b"\x01"):          # Home / Ctrl+A
                pos = 0
            elif key in (b"\x1b[F", b"\x05"):          # End / Ctrl+E
                pos = len(buf)
            elif key[0] >= 32 and key[0] != 127:          # 可打印字符，插在光标处
                text = read_char(fd, key).decode("utf-8", "ignore")
                buf = buf[:pos] + text + buf[pos:]
                pos += len(text)
            draw(buf, pos)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)   # 一定要把终端还回去


if __name__ == "__main__":
    main()
