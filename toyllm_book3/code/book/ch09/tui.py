"""第九章：自己算帧、自己写字节的一个小 TUI。

界面只有三块：上面是记录区（流式输出往这里长），中间一行状态，最下面
一个输入框。每一帧先算成几行文字，再和上一帧逐行比，只把变了的行写到
终端。没有第三方库。

    python3 tui.py            # 真终端里跑，打字、回车、Esc 取消、Ctrl+C 退出
    python3 tui.py --full     # 对照组：每帧清屏重画全部
    python3 tui.py --sync     # 打开同步输出 ESC[?2026h/l
"""
import os
import select
import sys
import termios
import time
import tty
import unicodedata

PROMPT = "› "
STYLES = {
    "": "",
    "dim": "\x1b[2m",
    "bold": "\x1b[1m",
    "ok": "\x1b[32m",
    "bad": "\x1b[31m",
    "warn": "\x1b[33m",
}
RESET = "\x1b[0m"


# ---- 宽度：一个汉字占两格 ----

def cell_width(ch):
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def cells(text):
    return sum(cell_width(ch) for ch in text)


def clip(text, width):
    """按显示宽度截断，别让一行的字节数超过终端的列数。"""
    out, w = "", 0
    for ch in text:
        w += cell_width(ch)
        if w > width:
            break
        out += ch
    return out


def wrap(text, width):
    """按显示宽度折行。真产品要照顾西文单词边界，这里只按格子切。"""
    if width <= 0:
        return []
    lines, cur, w = [], "", 0
    for ch in text:
        c = cell_width(ch)
        if w + c > width:
            lines.append(cur)
            cur, w = "", 0
        cur += ch
        w += c
    lines.append(cur)
    return lines


def paint(style, text):
    if not style or not text:
        return text
    return STYLES[style] + text + RESET


# ---- 状态与画面 ----

class App:
    """状态决定画面：改完状态调 emit()，别的什么都不用管。"""

    def __init__(self, cols=72, rows=12, sync=False):
        self.cols, self.rows = cols, rows
        self.log = []                     # 已经定稿的行：(样式, 文字)
        self.live = ("", "")              # 正在流的那段：(样式, 文字)
        self.status = ""
        self.buf = ""                     # 输入框
        self.pos = 0                      # 光标在 buf 里的下标（按字符算）
        self.history = []                 # 提交过的输入
        self.hist_at = None
        self.prev = None                  # 上一帧
        self.prev_col = 0                 # 上一帧光标停在哪一列
        self.sync = sync                  # 一帧用一个同步块包起来
        self.streaming = False

    # 画面：把状态算成 rows 行

    def render(self):
        body = self.rows - 2
        lines = []
        for style, text in self.log:
            for piece in wrap(text, self.cols):
                lines.append((style, piece))
        if self.live[1]:
            for piece in wrap(self.live[1], self.cols):
                lines.append((self.live[0], piece))
        self.scrolled = max(0, len(lines) - body)   # 被顶出去的行数
        lines = lines[-body:] if body else []
        while len(lines) < body:
            lines.insert(0, ("", ""))
        out = [paint(style, text) for style, text in lines]
        out.append(paint("dim", clip(self.status, self.cols)))
        out.append(paint("", clip(PROMPT + self.buf, self.cols)))
        return out

    def input_col(self):
        """输入框里的光标该停在第几列，从 1 数，给 ESC[<n>G 用。"""
        return cells(PROMPT) + cells(self.buf[:self.pos]) + 1

    # 字节：只写变了的行

    def emit(self):
        rows = self.render()
        col = self.input_col()
        if self.prev is None:
            out = rows[0] + "".join("\r\n" + row for row in rows[1:])
            out += f"\x1b[{col}G"
        else:
            changed = [i for i in range(self.rows) if rows[i] != self.prev[i]]
            if not changed:                        # 只有光标动了，就只挪光标
                self.prev = rows
                if col == self.prev_col:
                    return b""
                self.prev_col = col
                return f"\x1b[{col}G".encode()
            out, cur = f"\x1b[{self.rows - 1}A", 0
            for i in changed:
                if i > cur:
                    out += f"\x1b[{i - cur}B"      # 跳过的行不写，只移动光标
                out += "\r" + rows[i] + "\x1b[K"   # 变了就整行重写，擦掉尾巴
                cur = i
            if cur != self.rows - 1:
                out += f"\x1b[{self.rows - 1 - cur}B"
            out += f"\x1b[{col}G"
        self.prev, self.prev_col = rows, col
        if self.sync:
            out = "\x1b[?2026h" + out + "\x1b[?2026l"
        return out.encode()


class FullApp(App):
    """对照组：每帧清屏、整屏重画。第九章要证明的就是它有多贵。"""

    def emit(self):
        rows = self.render()
        out = "\x1b[H\x1b[2J" + "\r\n".join(rows)
        out += f"\x1b[{self.input_col()}G"
        self.prev = rows
        return out.encode()


# ---- 按键 ----

def read_key(fd):
    """raw 模式下读一个按键。方向键以 ESC 打头，要按格式读完整（第八章）。"""
    ch = os.read(fd, 1)
    if ch != b"\x1b":
        return ch
    if not select.select([fd], [], [], 0.02)[0]:
        return ch                             # 单独一个 Esc
    seq = ch + os.read(fd, 1)
    if seq[1:2] == b"[":
        while len(seq) < 3 or not 0x40 <= seq[-1] <= 0x7E:
            seq += os.read(fd, 1)
    return seq


def read_char(fd, first):
    """UTF-8 的一个汉字是三个字节，看首字节补齐再解码。"""
    need = 0
    b = first[0]
    if b & 0xE0 == 0xC0:
        need = 1
    elif b & 0xF0 == 0xE0:
        need = 2
    elif b & 0xF8 == 0xF0:
        need = 3
    while need:
        first += os.read(fd, 1)
        need -= 1
    return first


def apply_key(app, key, text=""):
    """改状态。返回 True 表示该退出。"""
    if key in (b"\x1b[H", b"\x01"):
        app.pos = 0
    elif key in (b"\x1b[F", b"\x05"):
        app.pos = len(app.buf)
    elif key == b"\x1b[D":
        app.pos = max(0, app.pos - 1)
    elif key == b"\x1b[C":
        app.pos = min(len(app.buf), app.pos + 1)
    elif key in (b"\x7f", b"\x08"):
        if app.pos > 0:
            app.buf = app.buf[:app.pos - 1] + app.buf[app.pos:]
            app.pos -= 1
    elif key == b"\x1b[3~":
        app.buf = app.buf[:app.pos] + app.buf[app.pos + 1:]
    elif key in (b"\x1b[A", b"\x1b[B"):        # 上/下翻历史
        if app.history:
            if app.hist_at is None:
                app.hist_at = len(app.history)
            app.hist_at += -1 if key == b"\x1b[A" else 1
            app.hist_at = max(0, min(len(app.history), app.hist_at))
            app.buf = app.history[app.hist_at] if app.hist_at < len(app.history) else ""
            app.pos = len(app.buf)
    elif key in (b"\r", b"\n"):
        if app.buf.strip():
            app.log.append(("bold", PROMPT + app.buf))
            app.history.append(app.buf)
            app.buf, app.pos, app.hist_at = "", 0, None
    elif app.streaming and key in (b"\x1b", b"\x03"):
        app.streaming = False                  # Esc / Ctrl+C：停这一轮，不退出
        app.live = ("", "")
        app.log.append(("warn", "（已中断，这一轮不进历史）"))
    elif key == b"\x03":
        return True                            # 没在流的时候，Ctrl+C 退出
    elif text:
        app.buf = app.buf[:app.pos] + text + app.buf[app.pos:]
        app.pos += len(text)
    return False


# ---- 真终端里跑 ----

def main():
    full = "--full" in sys.argv
    sync = "--sync" in sys.argv
    app = (FullApp if full else App)(sync=sync)
    app.log.append(("dim", "（空记录，等模型说话）"))
    fd = 0
    old = termios.tcgetattr(fd)
    tty.setraw(fd)
    try:
        sys.stdout.write(app.emit().decode())
        sys.stdout.flush()
        while True:
            key = read_key(fd)
            text = ""
            if len(key) == 1 and key[0] >= 32 and key[0] != 127:
                text = read_char(fd, key).decode("utf-8", "ignore")
            if apply_key(app, key, text):
                break
            frame = app.emit()
            if frame:
                sys.stdout.write(frame.decode())
                sys.stdout.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        sys.stdout.write("\r\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
