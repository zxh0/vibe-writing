"""第八章：把常用的控制序列喂给 screen.py，看它们各自让屏幕变成什么样。

    python3 modes.py
"""
from screen import Screen


def show(title, seq, before=""):
    s = Screen(28, 3)
    if before:
        s.feed(before)
    s.feed(seq)
    print(f"== {title} ==")
    print(f"   字节    {seq!r}")
    for line in s.render():
        print(f"   屏幕    |{line}")
    print()


def main():
    show("写一行字", "hello")
    show("回车回到行首，覆盖着写", "\rXY")

    # 覆盖着写为什么必须配一个擦除：新内容短，旧内容会留个尾巴
    naive = "\r下载中 7%"
    fixed = "\r下载中 7%\x1b[K"
    print("== 覆盖着写，新内容更短 ==")
    s = Screen(28, 2)
    s.feed("下载中 100%")
    s.feed(naive)
    print(f"   字节    {naive!r}")
    print(f"   屏幕    |{s.render()[0]}    ← 末尾那个 0 是上一帧剩的")
    s2 = Screen(28, 2)
    s2.feed("下载中 100%")
    s2.feed(fixed)
    print(f"   字节    {fixed!r}")
    print(f"   屏幕    |{s2.render()[0]}")
    print()

    show("光标左移三格再写", "\x1b[3DXY", before="abcdef")
    show("三种擦除（光标在第 6 格）", "\x1b[K", before="abcdefghij\x1b[5D")
    show("三种擦除：擦到行首", "\x1b[1K", before="abcdefghij\x1b[5D")
    show("三种擦除：整行", "\x1b[2K", before="abcdefghij\x1b[5D")
    show("清屏并把光标搬到左上角", "\x1b[2J\x1b[H", before="第一行\r\n第二行")

    print("== 主屏幕与备用屏幕 ==")
    s = Screen(28, 3)
    s.feed("命令行里刚才的输出\r\n$ ")
    print(f"   进之前  {s.render()[:2]}")
    s.feed("\x1b[?1049h")
    s.feed("全屏界面画在这里")
    print(f"   备用屏  {s.render('alt')[:1]}")
    s.feed("\x1b[?1049l")
    print(f"   退出后  {s.render()[:2]}    ← 主屏幕原样回来")
    print()

    print("== 只改状态、不改画面的几个模式 ==")
    s = Screen(28, 3)
    for seq, name in (("\x1b[?2004h", "括号粘贴开"), ("\x1b[?2026h", "同步输出开"),
                      ("\x1b[?25l", "隐藏光标")):
        s.feed(seq)
    print(f"   打开的私有模式  {sorted(s.modes)}，光标可见 {s.cursor_visible}")


if __name__ == "__main__":
    main()
