"""第九章：量一量「清屏重画」和「只写变了的行」差多少。

三种写法跑同一段流：全量重画、差分重画、差分加同步输出。每一帧的字节都
喂给 screen.py 那个模型，顺便数一件眼睛看不到的事：一帧写到一半时，屏幕上
有多少个字节的位置既不是上一帧、也不是这一帧，那就是「闪」的窗口。

    python3 bench.py            # 打印表格，写 data/results.json
"""
import json
import time

import stream
from screen import Screen
from tui import App, FullApp

COLS, ROWS = 72, 12
PER_FRAME = 2                       # 一帧来两个字，够跑五十多帧


def run(app_cls, sync=False):
    app = app_cls(cols=COLS, rows=ROWS, sync=sync)
    app.log = list(stream.SEED)
    app.status = stream.status(0, 0)
    screen = Screen(COLS, ROWS)
    before_bytes = app.emit()       # 第一帧
    for ch in before_bytes.decode():
        screen.feed(ch)
    sizes, tears, frames, spent = [], 0, 0, 0.0
    for i, (piece, toks) in enumerate(stream.frames(per_frame=PER_FRAME)):
        app.live = ("", app.live[1] + piece)
        app.status = stream.status(i, toks)
        t0 = time.perf_counter()
        data = app.emit()
        spent += time.perf_counter() - t0
        if not data:
            continue
        before = screen.fingerprint()
        seen = []
        for ch in data.decode():
            screen.feed(ch)
            seen.append(screen.fingerprint())
        after = screen.fingerprint()
        tears += sum(1 for fp in seen if fp != before and fp != after)
        sizes.append(len(data))
        frames += 1
    return {
        "frames": frames,
        "bytes": sum(sizes),
        "frame_max": max(sizes),
        "frame_avg": sum(sizes) / len(sizes),
        "tears": tears,
        "emit_ms": spent * 1000 / frames,
        "sizes": sizes,
    }


def typing(app_cls, text="写一个终端界面"):
    """输入框：每打一个汉字算一帧，看一帧要写多少字节。"""
    app = app_cls(cols=COLS, rows=ROWS)
    app.log = list(stream.SEED)
    app.status = "就绪"
    screen = Screen(COLS, ROWS)
    for ch in app.emit().decode():
        screen.feed(ch)
    total = 0
    for ch in text:
        app.buf += ch
        app.pos = len(app.buf)
        data = app.emit()
        total += len(data)
        for c in data.decode():
            screen.feed(c)
    return total, screen


def main():
    result = {}
    for name, cls, sync in (("full", FullApp, False),
                            ("diff", App, False),
                            ("diff+sync", App, True)):
        result[name] = run(cls, sync=sync)

    print(f"== {result['diff']['frames']} 帧流式输出，"
          f"{COLS}x{ROWS} 的面板 ==")
    print(f"{'写法':10s} {'总字节':>8s} {'每帧平均':>9s} "
          f"{'最大':>6s} {'撕裂字节':>9s} {'算一帧（毫秒）':>12s}")
    for name, r in result.items():
        print(f"{name:10s} {r['bytes']:8d} {r['frame_avg']:9.1f} "
              f"{r['frame_max']:6d} {r['tears']:9d} {r['emit_ms']:12.2f}")

    # 窗口变窄：差分失效，整块都要重写
    nar = {}
    for name, cls in (("full", FullApp), ("diff", App)):
        app = cls(cols=COLS, rows=ROWS)
        app.log = list(stream.SEED)
        app.status = "就绪"
        app.emit()
        app.cols = 40
        app.prev = None
        nar[name] = len(app.emit())
    result["resize"] = nar
    print(f"\n== 一行 resize（72 列变 40 列）==")
    print(f"全量 {nar['full']} 字节，差分 {nar['diff']} 字节，"
          f"两版都等于重画一整块")

    t_full, _ = typing(FullApp)
    t_diff, _ = typing(App)
    result["typing"] = {"full": t_full, "diff": t_diff, "chars": 7}
    print(f"\n== 打七个汉字，七帧 ==")
    print(f"全量重画 {t_full} 字节，差分 {t_diff} 字节，"
          f"差 {t_full / t_diff:.1f} 倍")

    json.dump(result, open("data/results.json", "w"), indent=2)
    print("\n结果写进 data/results.json")


if __name__ == "__main__":
    main()
