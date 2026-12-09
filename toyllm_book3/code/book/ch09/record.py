"""第九章：把界面录成静态的几帧，看得见才算数。

每一帧都走一遍真实路径：App 算出字节、screen.py 把字节跑成画面、再打印。
输入框那几帧多印一行，用 ^ 标出光标停在哪一格。

    python3 record.py
"""
import stream
from screen import Screen
from tui import App

COLS, ROWS = 72, 12


class Recorder:
    def __init__(self, cols=COLS, rows=ROWS):
        self.app = App(cols=cols, rows=rows)
        self.app.log = list(stream.SEED)
        self.screen = Screen(cols, rows)
        self.cols, self.rows = cols, rows

    def show(self, label):
        data = self.app.emit()
        for ch in data.decode():
            self.screen.feed(ch)
        print(f"--- {label}  （这一帧 {len(data)} 字节）")
        for line in self.screen.render():
            print(f"  |{line}")
        print(f"  |{' ' * self.screen.x}^")
        return len(data)

    def stream(self, n, start=0):
        for i, (piece, toks) in enumerate(stream.frames(per_frame=2)):
            if i < start:
                continue
            if i >= start + n:
                break
            self.app.live = ("", self.app.live[1] + piece)
            self.app.status = stream.status(i, toks)

    def type(self, text):
        for ch in text:
            self.app.buf += ch
            self.app.pos = len(self.app.buf)

    def key(self, code):
        """按一个键。这里只用到退格、左移、回车。"""
        from tui import apply_key
        apply_key(self.app, code.encode())


def main():
    print("== 一帧的画面：记录区、状态栏、输入框 ==")
    rec = Recorder()
    rec.app.status = "就绪，等输入"
    rec.show("启动")

    print("\n== 流式输出的中间一帧，正文长到折行 ==")
    rec.stream(26)
    rec.show("流到一半")

    print("\n== 一轮结束：正文定稿，工具输出折起来 ==")
    rec.stream(80, start=26)
    rec.app.log.append(("", rec.app.live[1]))
    rec.app.live = ("", "")
    rec.app.status = "上一轮用完 1,204 词元，0.0031 美元"
    rec.show("收尾")

    print("\n== 输入框：打汉字、退格、左移 ==")
    rec.app.buf, rec.app.pos, rec.app.status = "", 0, "就绪"
    rec.type("写一个终端")
    rec.show("打完五个字")
    rec.key("\x7f")
    rec.show("退格一下")
    rec.key("\x1b[D")
    rec.key("\x1b[D")
    rec.show("左移两格")

    print("\n== 窗口变窄：一次 resize 之后的第一帧 ==")
    rec.app.cols = 40
    rec.app.prev = None                 # 宽度变了，上一帧没法比，整块重画
    rec.screen = Screen(40, ROWS)
    n = rec.show("40 列")
    print(f"  这一帧写了 {n} 字节，整块都变了：折行位置变了")


if __name__ == "__main__":
    main()
