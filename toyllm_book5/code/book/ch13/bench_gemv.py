"""矩阵乘向量：cuBLAS、CUDA版、Triton版，以及Triton的块取多大。

    python book/ch13/bench_gemv.py

和第8章一样，准备好几份同样大小的权重轮流用，让L2保持“冷”的，时间用
CUDA Graph量。形状是合并以后的五个：qkv (960, 576)、o (576, 576)、
gate_up (3072, 576)、down (576, 1536)、lm_head (49152, 576)。
一、三种写法，fp32和fp16，最后按每步decode用的次数合计。
二、Triton版的块：一个程序算几行BR，一次读几列BC，几个warp（fp16）。
"""

import itertools

import torch
import torch.nn.functional as F

import kernels
from gpu import graph_time, pad, rpad, us

try:
    import triton_matmul as tm
except ImportError:
    raise SystemExit("没有Triton")

SHAPES = [("qkv", 960, 576, 30), ("o", 576, 576, 30),
          ("gate_up", 3072, 576, 30), ("down", 576, 1536, 30),
          ("lm_head", 49152, 576, 1)]             # 最后是每步用几次
COLD = 16 << 20                                   # 轮流用的权重至少16MB


def weights(rows, cols, dtype):
    size = 2 if dtype == torch.float16 else 4
    n = max(2, -(-COLD // (rows * cols * size)))
    return [torch.randn(rows, cols, device="cuda", dtype=dtype) * 0.05
            for _ in range(n)]


def measure(fn, ws, x):
    it = itertools.cycle(ws)
    return graph_time(lambda: fn(x, next(it)), "cuda", n=max(20, len(ws)),
                      reps=10)


def three_ways():
    fns = (F.linear, kernels.gemv, tm.gemv)
    for dtype in (torch.float32, torch.float16):
        print(f"\n一、{str(dtype)[6:]}，L2是冷的（每格：耗时和GB/s）")
        print(pad("形状", 10) + "".join(
            rpad(n, 16) for n in ("cuBLAS", "CUDA版", "Triton版")))
        total, nbytes = [0.0] * 3, 0
        for name, rows, cols, times in SHAPES:
            ws = weights(rows, cols, dtype)
            x = torch.randn(1, cols, device="cuda", dtype=dtype)
            size = ws[0].numel() * ws[0].element_size()
            ts = [measure(f, ws, x) for f in fns]
            total = [a + t * times for a, t in zip(total, ts)]
            nbytes += size * times
            print(pad(name, 10) + "".join(
                f"{us(t):>11}{size / t / 1e9:>5.0f}" for t in ts))
        print(pad("一步合计", 10) + "".join(f"{us(t):>11}     "
                                         for t in total))
        print(f"读{nbytes / 1e6:.1f}MB权重，按每秒239GB算最快"
              f"{us(nbytes / 239e9)}")


def blocks():
    print("\n二、Triton版的块，fp16")
    print(pad("BR x BC", 11) + rpad("warp", 6) + rpad("qkv", 10)
          + rpad("gate_up", 10) + rpad("lm_head", 10))
    data = []
    for i in (0, 2, 4):
        _, rows, cols, _ = SHAPES[i]
        data.append((weights(rows, cols, torch.float16),
                     torch.randn(1, cols, device="cuda",
                                 dtype=torch.float16)))
    for br, bc in ((1, 64), (4, 64), (8, 64), (16, 64), (32, 64), (8, 16),
                   (8, 32)):
        for nw in (1, 4, 8):
            ts = [measure(lambda x, w: tm.gemv(x, w, br, bc, nw), ws, x)
                  for ws, x in data]
            print(pad(f"{br} x {bc}", 11) + f"{nw:>6}"
                  + "".join(f"{us(t):>10}" for t in ts), flush=True)


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    three_ways()
    blocks()


if __name__ == "__main__":
    main()
