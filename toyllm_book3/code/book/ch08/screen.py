"""第八章：一个只认常用序列的小终端模型。

真正的终端模拟器要处理几百条序列，这里只实现这一章用到的那几条：
光标移动、擦除、换行回车的换算、主屏幕与备用屏幕的切换。有了它，
就能把一串字节“跑”出结果，看清程序到底让终端做了什么。

    from screen import Screen
    s = Screen(40, 6)
    s.feed("hello\\x1b[Krld")
    print(s.dump())
"""

PRINTABLE = " "


class Screen:
    def __init__(self, cols=40, rows=6):
        self.cols, self.rows = cols, rows
        self.main = self.blank()
        self.alt = self.blank()
        self.buf = self.main              # 现在画在哪个屏上
        self.x = self.y = 0               # 光标，从 0 开始
        self.modes = set()                # 程序打开的那些私有模式，比如 2004
        self.cursor_visible = True        # ?25l 之后是 False
        self.title = ""                   # OSC 2 设的窗口标题
        self.link = ""                    # OSC 8 设的超链接地址
        self.fed = 0                      # 吃了多少字节

    def blank(self):
        return [[" "] * self.cols for _ in range(self.rows)]

    # ---- 画 ----

    def put(self, ch):
        if self.x >= self.cols:           # 到行尾自动换行，这是终端自己做的
            self.x = 0
            self.linefeed()
        self.buf[self.y][self.x] = ch
        self.x += 1

    def linefeed(self):
        self.y += 1
        if self.y >= self.rows:           # 到底了往上滚一行
            self.buf.pop(0)
            self.buf.append([" "] * self.cols)
            self.y = self.rows - 1

    def erase_line(self, how):
        row = self.buf[self.y]
        if how == 0:                      # 从光标擦到行尾，光标不动
            for i in range(self.x, self.cols):
                row[i] = " "
        elif how == 1:                    # 从行首擦到光标
            for i in range(0, min(self.x + 1, self.cols)):
                row[i] = " "
        else:                             # 整行
            for i in range(self.cols):
                row[i] = " "

    def erase_display(self, how):
        if how == 2:
            self.buf[:] = self.blank()
        elif how == 0:
            self.erase_line(0)
            for y in range(self.y + 1, self.rows):
                self.buf[y] = [" "] * self.cols

    # ---- 解析 ----

    def feed(self, text):
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "\x1b" and i + 1 < len(text):
                nxt = text[i + 1]
                if nxt == "[":                       # CSI：控制序列
                    j = i + 2
                    while j < len(text) and not ("@" <= text[j] <= "~"):
                        j += 1
                    if j >= len(text):
                        return
                    self.csi(text[i + 2:j], text[j])
                    i = j + 1
                    continue
                if nxt == "]":                       # OSC：以 BEL 结尾的字符串
                    j = text.find("\x07", i + 2)
                    if j < 0:
                        return
                    self.osc(text[i + 2:j])
                    i = j + 1
                    continue
                i += 2                               # 别的两字节序列，跳过
                continue
            if ch == "\r":
                self.x = 0
            elif ch == "\n":
                self.linefeed()
            elif ch == "\b":
                self.x = max(0, self.x - 1)
            elif ch >= " ":
                self.put(ch)
            i += 1
            self.fed += 1

    def csi(self, params, final):
        private = params.startswith("?")
        if private:
            params = params[1:]
        nums = [int(p) if p.isdigit() else 0 for p in params.split(";")] if params else []
        n = nums[0] if nums else 0

        if private and final in "hl":
            for m in nums:
                if m == 25:                       # 光标显示是反着的：l 是藏起来
                    self.cursor_visible = (final == "h")
                    continue
                if final == "h":
                    self.modes.add(m)
                    if m == 1049:                    # 进备用屏幕
                        self.saved = (self.x, self.y)
                        self.buf = self.alt
                        self.buf[:] = self.blank()
                        self.x = self.y = 0
                else:
                    self.modes.discard(m)
                    if m == 1049:                    # 回主屏幕
                        self.buf = self.main
                        self.x, self.y = self.saved or (0, 0)
            return

        if final == "H" or final == "f":
            row = (nums[0] if nums else 1) or 1
            col = (nums[1] if len(nums) > 1 else 1) or 1
            self.y = min(row - 1, self.rows - 1)
            self.x = min(col - 1, self.cols - 1)
        elif final == "A":
            self.y = max(0, self.y - (n or 1))
        elif final == "B":
            self.y = min(self.rows - 1, self.y + (n or 1))
        elif final == "C":
            self.x = min(self.cols - 1, self.x + (n or 1))
        elif final == "D":
            self.x = max(0, self.x - (n or 1))
        elif final == "K":
            self.erase_line(n)
        elif final == "J":
            self.erase_display(n)
        # m（颜色）、h/l（非私有模式）这里不画效果，只当没看见

    def osc(self, body):
        if body.startswith("2;"):
            self.title = body[2:]
        elif body.startswith("8;"):
            parts = body.split(";", 2)
            self.link = parts[2] if len(parts) > 2 else ""

    # ---- 看 ----

    def render(self, which="main"):
        buf = self.main if which == "main" else self.alt
        return ["".join(row).rstrip() for row in buf]

    def dump(self, which="main"):
        return "\n".join(f"|{line}" for line in self.render(which))
