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
