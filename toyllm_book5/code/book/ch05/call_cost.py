"""第4章留下的问题：调用一次自己写的kernel，CPU这边要花多少时间？

    python book/ch05/call_cost.py

每种调用连续做2000次，最后同步一次，除以2000。GPU执行一个小kernel只要
两微秒多，比CPU发它快，所以量到的基本是CPU这边的时间。从什么也不做的
Python函数开始，一层一层往上加：进出C++、分配输出、启动kernel，再和
PyTorch原来的写法比。
"""

import time

import torch
import torch.nn.functional as F

import kernels
import model as M
from check_rope import tables
from gpu import pad, us

N = 2000


def per_call(fn):
    for _ in range(50):
        fn()
    torch.cuda.synchronize()
    best = None
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(N):
            fn()
        torch.cuda.synchronize()
        t = (time.perf_counter() - t0) / N
        best = t if best is None else min(best, t)
    return best


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    mod = kernels.module()
    M.USE_KERNELS = False          # M.rope走PyTorch原来的写法
    g = torch.randn(1, 1536, device="cuda", dtype=torch.float16)
    u = torch.randn(1, 1536, device="cuda", dtype=torch.float16)
    q = torch.randn(1, 9, 64, device="cuda",
                    dtype=torch.float16).transpose(0, 1)
    cos, sin = tables(torch.float16)
    c, s = cos[128:129], sin[128:129]

    def empty():
        pass

    rows = [
        ("Python空函数", empty),
        ("C++空函数noop", lambda: mod.noop(g)),
        ("torch.empty_like", lambda: torch.empty_like(g)),
        ("g * u（一个PyTorch kernel）", lambda: g * u),
        ("F.silu(g) * u（两个）", lambda: F.silu(g) * u),
        ("自己写的silu_mul，直接调", lambda: mod.silu_mul(g, u, 256, False)),
        ("自己写的silu_mul，经kernels.py",
         lambda: kernels.silu_mul(g, u)),
        ("PyTorch的rope（五个kernel）", lambda: M.rope(q, c, s)),
        ("自己写的rope", lambda: kernels.rope(q, c, s)),
    ]
    print(f"fp16，decode的大小，每种调用{N}次取平均，5遍里取最快的一遍")
    for name, fn in rows:
        print(f"{pad(name, 34)}{us(per_call(fn)):>10}")


if __name__ == "__main__":
    main()
