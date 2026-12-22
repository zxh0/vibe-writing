"""第一个Triton kernel：一个程序处理一块数据，以及编译要多久。

    python book/ch12/first_triton.py

一、10个数、每块4个，记下每个数是哪个程序、块里的第几个位置处理的，
    和第4章的whoami对照。
二、silu和F.silu比，有几个数不同，最多差多少。
三、编译：Triton在第一次调用时编译。换一个块大小、换一种精度，都要再
    编译一次；同样的再调一次就不用了。编译缓存放在临时目录里，保证
    每次运行都是从头编译。
"""

import os
import tempfile
import time

os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp()    # 要在导入之前设

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    raise SystemExit("没有Triton")

import triton_kernels as tk
from gpu import pad


@triton.jit
def whoami_kernel(program, place, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    i = pid * BLOCK + k
    tl.store(program + i, pid, mask=i < n)
    tl.store(place + i, k, mask=i < n)


def whoami(n=10, block=4):
    a = torch.zeros(n, dtype=torch.int32, device="cuda")
    b = torch.zeros_like(a)
    grid = (triton.cdiv(n, block),)
    whoami_kernel[grid](a, b, n, BLOCK=block)
    print(f"一、{n}个数，每块{block}个，启动{grid[0]}个程序")
    print(pad("第几个数", 16) + " ".join(f"{i:>2}" for i in range(n)))
    print(pad("程序", 16) + " ".join(f"{v:>2}" for v in a.tolist()))
    print(pad("块里的位置", 16) + " ".join(f"{v:>2}" for v in b.tolist()))


def check():
    x = torch.randn(1_000_003, device="cuda")
    ref, out = F.silu(x), tk.silu(x)
    diff = (out - ref).abs()
    print(f"\n二、silu，{x.numel():,}个数，和F.silu不同的有"
          f"{int((out != ref).sum()):,}个，最多差{diff.max().item():.2e}")


def compile_times():
    print("\n三、调用一次要多久（含编译，等GPU算完）")
    x = torch.randn(4096, device="cuda")
    h = x.half()
    for name, fn in (
            ("silu，每块512个，第一次", lambda: tk.silu(x, block=512)),
            ("silu，每块512个，第二次", lambda: tk.silu(x, block=512)),
            ("silu，每块256个，第一次", lambda: tk.silu(x, block=256)),
            ("silu_mul，fp32，第一次", lambda: tk.silu_mul(x, x)),
            ("silu_mul，fp16，第一次", lambda: tk.silu_mul(h, h)),
            ("silu_mul，fp16，第二次", lambda: tk.silu_mul(h, h))):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        print(f"{pad(name, 28)}{(time.perf_counter() - t0) * 1e3:>10.2f}ms")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    print(f"triton {triton.__version__}")
    whoami()
    check()
    compile_times()


if __name__ == "__main__":
    main()
