"""第九章：第八章那个小终端模型的加强版。

相比 ch08/screen.py，多了三样这一章用得上的东西：两格宽的汉字（占两格，
第二格放个占位符）、设置光标列 `ESC[<n>G`、同步输出 `ESC[?2026h/l`
（两个标记之间收到的字节先攒着，看到 l 才一次刷到屏幕上）。

    from screen import Screen
    s = Screen(72, 12)
    s.feed(open("frame.bin", "rb").read().decode())
    print(s.dump())
"""
import unicodedata

PLACEHOLDER = "\x00"


def cell_width(ch):
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


class Screen:
    def __init__(self, cols=72, rows=12):
        self.cols, self.rows = cols, rows
        self.main = self.blank()
        self.alt = self.blank()
        self.buf = self.main              # 现在画在哪张屏上
        self.x = self.y = 0
        self.modes = set()
        self.cursor_visible = True
        self.syncing = False              # 在 ?2026h 和 ?2026l 之间
        self.queued = ""                  # 同步块里攒下的字节
        self.inbuf = ""                   # 没收全的序列
        self.fed = 0

    def blank(self):
        return [[" "] * self.cols for _ in range(self.rows)]

    # ---- 画 ----

    def put(self, ch):
        w = cell_width(ch)
        if w == 0:
            return                        # 组合符号，这一章不画
        if self.x + w > self.cols:
            self.x = 0
            self.linefeed()
        self.buf[self.y][self.x] = ch
        if w == 2 and self.x + 1 < self.cols:
            self.buf[self.y][self.x + 1] = PLACEHOLDER
        self.x = min(self.cols, self.x + w)

    def linefeed(self):
        self.y += 1
        if self.y >= self.rows:           # 到底了往上滚一行
            self.buf.pop(0)
            self.buf.append([" "] * self.cols)
            self.y = self.rows - 1

    def erase_line(self, how):
        row = self.buf[self.y]
        if how == 0:
            for i in range(self.x, self.cols):
                row[i] = " "
        elif how == 1:
            for i in range(0, min(self.x + 1, self.cols)):
                row[i] = " "
        else:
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

    def feed(self, data):
        """喂一段字节（或字符串）。没收全的序列留到下一批。"""
        self.inbuf += data
        self.inbuf = self._parse(self.inbuf)

    def _parse(self, text):
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "\x1b":
                if i + 1 >= len(text):
                    break
                nxt = text[i + 1]
                if nxt == "[":
                    j = i + 2
                    while j < len(text) and not ("@" <= text[j] <= "~"):
                        j += 1
                    if j >= len(text):
                        break                        # 序列还没收全
                    self._csi(text[i + 2:j], text[j])
                    i = j + 1
                    continue
                if nxt == "]":                       # OSC，跳过，以 BEL 结尾
                    j = text.find("\x07", i + 2)
                    if j < 0:
                        break
                    i = j + 1
                    continue
                i += 2
                continue
            self._char(ch)
            i += 1
        return text[i:]

    def _char(self, ch):
        if self.syncing:
            self.queued += ch
            return
        if ch == "\r":
            self.x = 0
        elif ch == "\n":
            self.linefeed()
        elif ch == "\b":
            self.x = max(0, self.x - 1)
        elif ch >= " ":
            self.put(ch)
        self.fed += 1

    def _csi(self, params, final):
        private = params.startswith("?")
        raw = params                             # 攒字节时要原样放回去
        if private:
            params = params[1:]
        nums = [int(p) if p.isdigit() else 0
                for p in params.split(";")] if params else []
        n = nums[0] if nums else 0

        if final in "hl" and 2026 in nums:           # 同步输出
            if final == "h":
                self.syncing, self.queued = True, ""
            else:
                self.syncing = False
                body, self.queued = self.queued, ""
                self._parse(body)                    # 一次刷到屏幕上
            return
        if self.syncing:                             # 块里的别的序列先攒着
            self.queued += "\x1b[" + raw + final
            return

        if private and final in "hl":
            for m in nums:
                if m == 25:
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
                        self.x, self.y = getattr(self, "saved", (0, 0))
            return

        if final in "Hf":
            row = (nums[0] if nums else 1) or 1
            col = (nums[1] if len(nums) > 1 else 1) or 1
            self.y = min(row - 1, self.rows - 1)
            self.x = min(col - 1, self.cols - 1)
        elif final == "G":
            self.x = min((n or 1) - 1, self.cols - 1)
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

    # ---- 看 ----

    def render(self):
        return ["".join(row).replace(PLACEHOLDER, "").rstrip()
                for row in self.buf]

    def dump(self):
        return "\n".join(f"|{line}" for line in self.render())

    def fingerprint(self):
        return tuple(self.render())
