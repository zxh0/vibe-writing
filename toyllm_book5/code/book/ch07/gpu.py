"""第二章各脚本共用的几个小工具：选设备、同步、计时。

GPU是异步的，计时必须先同步。CPU上没有这回事，这几个函数在CPU上也能跑，
只是退化成普通的perf_counter，方便在没有显卡的机器上先把脚本跑通。
"""

import statistics
import time
import unicodedata

import torch


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def time_host(fn, device, reps=20, warmup=3):
    """在CPU这边计时：前后各同步一次。返回每次的秒数列表。"""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        ts.append(time.perf_counter() - t0)
    return ts


def time_events(fn, device, reps=20, warmup=3):
    """用CUDA事件在GPU这边计时：事件也是排进队列里的，记的是GPU上的时刻。
    CPU上没有事件，退回time_host。返回每次的秒数列表。"""
    if not str(device).startswith("cuda"):
        return time_host(fn, device, reps, warmup)
    for _ in range(warmup):
        fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for s, e in zip(starts, ends):
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) / 1000 for s, e in zip(starts, ends)]


def graph_time(fn, device, n=50, reps=20):
    """把fn连续调用n次录进一个CUDA Graph，重放reps次，返回平均每次调用的秒数。

    重放时CPU只发一条命令，量到的就是GPU执行这n次本身的时间，
    不含CPU发kernel的开销。CPU上没有CUDA Graph，退回连续调用n次。"""
    if not str(device).startswith("cuda"):
        return med(time_host(lambda: [fn() for _ in range(n)], device,
                             reps=3, warmup=1)) / n
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):                         # 先在旁路上预热
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    return med(time_events(g.replay, device, reps=reps)) / n


def med(ts):
    return statistics.median(ts)


def us(t):
    """秒 -> 好读的字符串。"""
    if t < 1e-5:
        return f"{t * 1e6:.2f}us"
    if t < 1e-3:
        return f"{t * 1e6:.1f}us"
    if t < 1:
        return f"{t * 1e3:.2f}ms"
    return f"{t:.2f}s"


def pad(text, width):
    """按显示宽度补空格：中文字符占两列。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    return text + " " * max(width - w, 0)


def rpad(text, width):
    """按显示宽度在左边补空格，用于右对齐的表头。"""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    return " " * max(width - w, 0) + text
