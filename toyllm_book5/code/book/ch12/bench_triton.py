"""同一个算子，PyTorch、CUDA版、Triton版各要多久。

    python book/ch12/bench_triton.py

一、GPU上的时间（CUDA Graph量），decode、prefill和很大的输入，
    fp32和fp16。
二、RoPE换一种写法：块里先走遍各行、再走下一对。CUDA版这样写慢了几十倍
    （第5章），Triton版呢？
三、softmax：整行一块和在线，一行从128到8192个分数。
四、num_warps：rms_norm用1到8个warp。
五、CPU这一边：从Python调用一次kernel要多久（只管发，不等GPU算完）。
"""

import time

import torch

import kernels
import model as M
from gpu import graph_time, pad, rpad, us

try:
    import triton_kernels as tk
except ImportError:
    raise SystemExit("没有Triton")

from check_triton import tables

EPS, DTYPES = 1e-5, (torch.float32, torch.float16)


def rand(dtype, *s):
    return torch.randn(*s, device="cuda", dtype=dtype)


def cases(dtype):
    """逐个给出(名字, 三种写法)。"""
    for shape in ((1, 1536), (128, 1536), (1 << 24,)):
        g, u = rand(dtype, *shape), rand(dtype, *shape)
        yield (f"silu_mul {'x'.join(map(str, shape))}",
               lambda: M.silu_mul(g, u), lambda: kernels.silu_mul(g, u),
               lambda: tk.silu_mul(g, u))
    cos, sin = tables(dtype, 16384)
    for T in (1, 128, 16384):
        x = rand(dtype, T, 9, 64).transpose(0, 1)
        c, s = cos[:T], sin[:T]
        yield (f"rope 9x{T}x64", lambda: M.rope(x, c, s),
               lambda: kernels.rope(x, c, s), lambda: tk.rope(x, c, s))
    w = torch.rand(576, device="cuda", dtype=dtype) + 0.5
    for T in (1, 128, 16384):
        x = rand(dtype, T, 576)
        yield (f"rms_norm {T}x576", lambda: M.rms_norm(x, w, EPS),
               lambda: kernels.rms_norm(x, w, EPS, kind="block"),
               lambda: tk.rms_norm(x, w, EPS))
    for T, L in ((1, 129), (128, 128), (2048, 2048)):
        x = rand(dtype, 9, T, L)
        yield (f"softmax 9x{T}x{L}", lambda: M.softmax(x, 0.125),
               lambda: kernels.softmax(x, 0.125),
               lambda: tk.softmax(x, 0.125))


def three_ways():
    print("一、三种写法，GPU上的时间")
    for dtype in DTYPES:
        print(f"\n{str(dtype)[6:]}")
        print(pad("", 22) + rpad("PyTorch", 10) + rpad("CUDA版", 10)
              + rpad("Triton版", 10))
        for name, *fns in cases(dtype):
            print(f"{name:<22}" + "".join(
                f"{us(graph_time(f, 'cuda', n=10)):>10}" for f in fns))


def order():
    print("\n二、rope，9x16384x64，块里两个方向的先后")
    print(pad("", 10) + rpad("CUDA，合并", 13) + rpad("CUDA，不合并", 13)
          + rpad("Triton，先对", 13) + rpad("Triton，先行", 13))
    for dtype in DTYPES:
        x = rand(dtype, 9, 16384, 64)
        c, s = tables(dtype, 16384)
        fns = (lambda: kernels.rope(x, c, s),
               lambda: kernels.rope(x, c, s, coalesced=False),
               lambda: tk.rope(x, c, s),
               lambda: tk.rope(x, c, s, swapped=True))
        print(f"{str(dtype)[6:]:<10}" + "".join(
            f"{us(graph_time(f, 'cuda', n=10)):>13}" for f in fns))


def softmax_blocks():
    print("\n三、softmax，decode，(9, 1, L)，fp16")
    print(f"{'L':>7}" + rpad("CUDA版", 10) + rpad("整行一块", 10)
          + rpad("在线256", 10) + rpad("在线1024", 10))
    for L in (128, 512, 2048, 8192):
        x = rand(torch.float16, 9, 1, L)
        fns = (lambda: kernels.softmax(x, 0.125),
               lambda: tk.softmax(x, 0.125, kind="one"),
               lambda: tk.softmax(x, 0.125),
               lambda: tk.softmax(x, 0.125, block=1024))
        print(f"{L:>7}" + "".join(
            f"{us(graph_time(f, 'cuda', n=20)):>10}" for f in fns))


def warps():
    print("\n四、rms_norm，fp16，一个程序几个warp")
    print(pad("num_warps", 10) + rpad("1行", 10) + rpad("16384行", 10))
    w = torch.rand(576, device="cuda", dtype=torch.float16) + 0.5
    xs = [rand(torch.float16, T, 576) for T in (1, 16384)]
    for n in (1, 2, 4, 8):
        ts = [graph_time(lambda: tk.rms_norm(x, w, EPS, num_warps=n),
                         "cuda", n=10) for x in xs]
        print(f"{n:<10}" + "".join(f"{us(t):>10}" for t in ts))


def host_time(fn, n=200, reps=10):
    """CPU发一次要多久：连发n次，不等GPU，n小于GPU队列的长度。"""
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        ts.append((time.perf_counter() - t0) / n)
    return sorted(ts)[reps // 2]


def host_cost():
    print("\n五、CPU发一次要多久，fp16，decode的大小")
    print(pad("", 22) + rpad("PyTorch", 10) + rpad("CUDA版", 10)
          + rpad("Triton版", 10))
    for name, *fns in cases(torch.float16):
        if name in ("silu_mul 1x1536", "rope 9x1x64", "rms_norm 1x576"):
            print(f"{name:<22}" + "".join(
                f"{us(host_time(f)):>10}" for f in fns))


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    M.USE_KERNELS = False
    three_ways()
    order()
    softmax_blocks()
    warps()
    host_cost()


if __name__ == "__main__":
    main()
