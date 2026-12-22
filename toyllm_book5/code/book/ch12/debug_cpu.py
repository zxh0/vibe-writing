"""在CPU上调试Triton的kernel：TRITON_INTERPRET=1。

    python book/ch12/debug_cpu.py

设了这个环境变量，kernel不编译，由Python在CPU上解释执行，一个程序接一个
程序地跑。慢得多，但不需要显卡，而且kernel里可以直接print。
一、在kernel里print，看两个程序各拿到了哪些数。
二、把这一章的kernel都在CPU上跑一遍小的输入，和PyTorch核对。
"""

import os
import traceback

os.environ["TRITON_INTERPRET"] = "1"                   # 要在导入之前设

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    raise SystemExit("没有Triton")

import model as M
import triton_kernels as tk
from gpu import pad


@triton.jit
def peek_kernel(x, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + i, mask=i < n, other=0.0)
    print("i =", i)
    print("v =", v)


def attempt(name, fn):
    """跑一项，打印和PyTorch的最大差；出错了印出原因，接着跑下一项。"""
    try:
        out, ref = fn()
        diff = (out.float() - ref.float()).abs().max().item()
        print(f"{pad(name, 24)}最大差 {diff:.2e}")
    except Exception:
        print(f"{pad(name, 24)}失败")
        print(traceback.format_exc(limit=-2))


def main():
    print("一、6个数，每块4个")
    x = torch.arange(6, dtype=torch.float32) * 10
    peek_kernel[(2,)](x, 6, BLOCK=4)

    M.USE_KERNELS = False
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float16):
        print(f"\n二、{str(dtype)[6:]}，在CPU上和PyTorch核对")

        def rand(*s):
            return torch.randn(*s).to(dtype)

        g, u = rand(2, 1536), rand(2, 1536)
        ref = (F.silu(g.float()) * u.float()).to(dtype)
        attempt("silu_mul", lambda: (tk.silu_mul(g, u), ref))
        attempt("silu_mul_cat", lambda: (
            tk.silu_mul_cat(torch.cat((g, u), dim=1)), ref))
        q = rand(5, 9, 64).transpose(0, 1)
        half = rand(5, 32), rand(5, 32)
        c, s = (torch.cat((h, h), dim=1) for h in half)
        ref_q = M.rope(q.float(), c.float(), s.float())
        attempt("rope", lambda: (tk.rope(q, c, s), ref_q))
        x, w = rand(2, 576), rand(576)
        attempt("rms_norm", lambda: (
            tk.rms_norm(x, w, 1e-5), M.rms_norm(x, w, 1e-5)))
        d = rand(2, 576)
        attempt("add_rms_norm", lambda: (
            tk.add_rms_norm(x.clone(), d, w, 1e-5),
            M.rms_norm(x + d, w, 1e-5)))
        z = rand(2, 6, 300) * 8
        for kind in ("one", "online"):
            attempt(f"softmax，{kind}", lambda: (
                tk.softmax(z, 0.125, kind=kind),
                M.softmax(z.float(), 0.125)))


if __name__ == "__main__":
    main()
