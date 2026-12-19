"""量自己写的kernel：block大小的影响，以及融合以后省了多少。

    python book/ch04/bench_silu.py

一、silu，fp32，1600多万个数，每个block的线程数从32到1024，各量一遍，
    看耗时和达到的带宽。
二、silu_mul，三种大小（decode时的1536个数、prefill时的128x1536、
    1600多万个数），fp32和fp16：PyTorch原来的F.silu(g) * u（两个kernel）
    和自己写的融合版（一个kernel）比，GPU上的时间用CUDA Graph量，
    再看和PyTorch的结果有几个数不一样。
"""

import torch
import torch.nn.functional as F

import kernels
from gpu import graph_time, pad, rpad, us

BW = 239e9


def block_sizes():
    n = 1 << 24
    x = torch.randn(n, device="cuda")
    nbytes = 2 * 4 * n
    print(f"一、silu，fp32，{n:,}个数，读写{nbytes / 1e6:.0f}MB")
    print(rpad("每个block", 10) + rpad("block个数", 12) + rpad("耗时", 10)
          + rpad("带宽", 12))
    for threads in (32, 64, 128, 256, 512, 1024):
        t = graph_time(lambda: kernels.silu(x, threads), "cuda", n=10)
        blocks = (n + threads - 1) // threads
        print(f"{threads:>10}{blocks:>12,}{us(t):>10}"
              f"{nbytes / t / 1e9:>9.0f}GB/s")


def fused():
    print("\n二、silu_mul：PyTorch两个kernel，对比自己写的一个kernel")
    print(pad("大小", 14) + pad("精度", 10) + rpad("PyTorch", 10)
          + rpad("自己写的", 10) + rpad("上限", 9) + rpad("不同的数", 10))
    for shape in ((1, 1536), (128, 1536), (1 << 24,)):
        for dtype in (torch.float32, torch.float16):
            g = torch.randn(*shape, device="cuda", dtype=dtype)
            u = torch.randn(*shape, device="cuda", dtype=dtype)
            t_ref = graph_time(lambda: F.silu(g) * u, "cuda")
            t_our = graph_time(lambda: kernels.silu_mul(g, u), "cuda")
            bound = 3 * g.numel() * g.element_size() / BW
            diff = int((kernels.silu_mul(g, u) != F.silu(g) * u).sum())
            name = "x".join(str(s) for s in shape)
            print(f"{name:<14}{str(dtype)[6:]:<10}{us(t_ref):>10}"
                  f"{us(t_our):>10}{us(bound):>9}{diff:>10,}")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    block_sizes()
    fused()


if __name__ == "__main__":
    main()
