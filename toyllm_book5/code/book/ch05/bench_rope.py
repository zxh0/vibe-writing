"""量RoPE：合并访存和不合并，两种布局，读表和现算，以及decode的大小。

    python book/ch05/bench_rope.py

所有时间都用CUDA Graph量（第3章的graph_time），是GPU上的时间。
“读写”按最少的情况算：读一遍x，写一遍输出，cos和sin各读一半（后32维和
前32维的值一样，kernel只读前一半）。现算角度的版本不读表。
"""

import torch

import kernels
import model as M
from check_rope import THETA, tables
from gpu import graph_time, pad, rpad, us

T = 16384
H, D = 9, 64


def moved(x, table=True):
    n = x.numel() * x.element_size() * 2
    if table:
        n += 2 * x.shape[1] * D // 2 * x.element_size()
    return n


def row(name, fn, nbytes):
    t = graph_time(fn, "cuda", n=20)
    print(f"{pad(name, 30)}{us(t):>10}{nbytes / t / 1e9:>9.0f}GB/s")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    M.USE_KERNELS = False
    head = pad("", 30) + rpad("耗时", 10) + rpad("带宽", 13)
    for dtype in (torch.float32, torch.float16):
        name = str(dtype)[6:]
        cos, sin = tables(dtype)
        c = torch.cat([cos] * (T // cos.shape[0]))     # 位置不重要，凑够T行
        s = torch.cat([sin] * (T // sin.shape[0]))
        x = torch.randn(H, T, D, device="cuda", dtype=dtype)       # 连续
        xt = torch.randn(T, H, D, device="cuda",
                         dtype=dtype).transpose(0, 1)               # 视图
        n = moved(x)
        print(f"\n{name}，(9, {T}, 64)，读写{n / 1e6:.1f}MB")
        print(head)
        print("一、线程怎样对应数据")
        row("合并：相邻线程读同一行", lambda: kernels.rope(x, c, s), n)
        row("不合并：相邻线程读不同行",
            lambda: kernels.rope(x, c, s, coalesced=False), n)
        print("二、输入的布局")
        row("自己写的，(9, T, 64)连续", lambda: kernels.rope(x, c, s), n)
        row("自己写的，(T, 9, 64)转置", lambda: kernels.rope(xt, c, s), n)
        row("PyTorch，(9, T, 64)连续", lambda: M.rope(x, c, s), n)
        row("PyTorch，(T, 9, 64)转置", lambda: M.rope(xt, c, s), n)
        print("三、cos和sin：读表还是现算")
        row("读表", lambda: kernels.rope(x, c, s), n)
        row("现算", lambda: kernels.rope_compute(x, 0, THETA),
            moved(x, table=False))

    print("\n四、decode：一个词元，q是(9, 1, 64)，k是(3, 1, 64)")
    print(pad("", 14) + rpad("PyTorch", 10) + rpad("自己写的", 10)
          + rpad("现算", 10))
    for dtype in (torch.float32, torch.float16):
        cos, sin = tables(dtype)
        c, s = cos[128:129], sin[128:129]
        for heads in (9, 3):
            x = torch.randn(1, heads, D, device="cuda",
                            dtype=dtype).transpose(0, 1)
            t_ref = graph_time(lambda: M.rope(x, c, s), "cuda")
            t_our = graph_time(lambda: kernels.rope(x, c, s), "cuda")
            t_cmp = graph_time(lambda: kernels.rope_compute(x, 128, THETA),
                               "cuda")
            print(f"{str(dtype)[6:]:<8}{heads}个头{us(t_ref):>10}"
                  f"{us(t_our):>10}{us(t_cmp):>10}")


if __name__ == "__main__":
    main()
