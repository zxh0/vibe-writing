"""量RMSNorm：三种分工，各种行数，以及一个block里放多少个线程。

    python book/ch06/bench_rmsnorm.py

时间都用CUDA Graph量，是GPU上的时间。“读写”按最少的情况算：读一遍x，
写一遍输出，读一遍权重。

一、三种kernel和PyTorch，行数从1（decode）到16384，fp32和fp16。
二、一个block一行的版本，每个block的线程数从32到1024，1行和16384行。
三、一个warp一行的版本，每个block放几个warp（几行），16384行。
"""

import torch

import kernels
import model as M
from gpu import graph_time, pad, rpad, us

D, EPS = 576, 1e-5
ROWS = (1, 128, 1024, 16384)


def setup(rows, dtype):
    x = torch.randn(rows, D, device="cuda", dtype=dtype)
    w = torch.rand(D, device="cuda", dtype=dtype) + 0.5
    nbytes = (2 * rows * D + D) * x.element_size()
    return x, w, nbytes


def cell(fn, nbytes):
    t = graph_time(fn, "cuda", n=20)
    return f"{us(t):>9}{nbytes / t / 1e9:>5.0f}"


def kinds():
    M.USE_KERNELS = False
    print("一、三种分工（每格：耗时和GB/s）")
    names = ["PyTorch", "一个线程一行", "一个block一行", "一个warp一行"]
    for dtype in (torch.float32, torch.float16):
        print(f"\n{str(dtype)[6:]}")
        print(pad("行数", 8) + "".join(rpad(n, 16) for n in names))
        for rows in ROWS:
            x, w, n = setup(rows, dtype)
            cells = [cell(lambda: M.rms_norm(x, w, EPS), n)]
            for k in ("serial", "block", "warp"):
                cells.append(cell(
                    lambda: kernels.rms_norm(x, w, EPS, kind=k), n))
            print(f"{rows:<8}" + "".join("  " + c for c in cells))


def block_threads():
    print("\n二、一个block一行，每个block的线程数（fp32）")
    print(pad("线程数", 8) + rpad("1行", 16) + rpad("16384行", 16))
    small, big = setup(1, torch.float32), setup(16384, torch.float32)
    for t in (32, 64, 128, 256, 512, 1024):
        row = [cell(lambda: kernels.rms_norm(x, w, EPS, kind="block",
                                             threads=t), n)
               for x, w, n in (small, big)]
        print(f"{t:<8}" + "".join("  " + c for c in row))


def warp_threads():
    print("\n三、一个warp一行，每个block放几个warp（fp32，16384行）")
    x, w, n = setup(16384, torch.float32)
    for t in (32, 64, 128, 256, 512, 1024):
        print(f"{t // 32:>4}个warp  " + cell(
            lambda: kernels.rms_norm(x, w, EPS, kind="warp", threads=t), n))


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    kinds()
    block_threads()
    warp_threads()


if __name__ == "__main__":
    main()
