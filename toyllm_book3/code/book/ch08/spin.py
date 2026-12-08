"""第八章：一个会转圈的等待动画，不用任何库。

    python3 spin.py            # 按 Ctrl+C 停
    python3 spin.py --wrong    # 换成“每帧换一行”的写法，看看区别
    python3 spin.py --ticks 4  # 画四帧就退出，方便录下来看
"""
import os
import sys
import time

FRAMES = "|/-\\"
PROMPT = "正在读文件"
TICK = 0.12


def draw(ticks):
    """原地重画：回车回行首，写这一帧，擦掉行尾，再把光标挪回来。"""
    for i in range(ticks):
        frame = FRAMES[i % len(FRAMES)]
        line = f"{frame} {PROMPT} {i + 1}"
        sys.stdout.write("\r" + line + "\x1b[K")
        sys.stdout.flush()
        time.sleep(TICK)


def draw_wrong(ticks):
    """每帧换一行，滚得满屏都是。"""
    for i in range(ticks):
        frame = FRAMES[i % len(FRAMES)]
        print(f"{frame} {PROMPT} {i + 1}")
        time.sleep(TICK)


def main():
    wrong = "--wrong" in sys.argv
    ticks = int(sys.argv[sys.argv.index("--ticks") + 1]) if "--ticks" in sys.argv else 10 ** 9

    sys.stdout.write("\x1b[?25l")           # 藏光标，不然它会在末尾闪
    try:
        (draw_wrong if wrong else draw)(ticks)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\r\x1b[K")        # 先回行首，再擦掉这一行
        sys.stdout.write("\x1b[?25h")       # 把光标还回去
        sys.stdout.flush()


if __name__ == "__main__":
    main()
