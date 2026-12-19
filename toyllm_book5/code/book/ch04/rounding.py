"""舍入一次还是两次：自己写的silu_mul和PyTorch在fp16下为什么不一样。

    python book/ch04/rounding.py

一、100万对随机数，fp16。三种算法：PyTorch原来的F.silu(g) * u（先把silu
    舍入成fp16，乘完再舍入一次），自己写的舍入一次，自己写的舍入两次。
    以fp64算出的结果为准，看每种算法和它差多少，以及彼此有几个数不同。
二、把三种算法分别放进引擎，fp16生成60个词元，和CPU上的fp32逐个核对。
"""

import torch
import torch.nn.functional as F

import kernels
import model as M
from generate import PROMPT

N = 60


def elementwise():
    g = torch.randn(1 << 20, device="cuda").half() * 4
    u = torch.randn(1 << 20, device="cuda").half()
    exact = F.silu(g.double()) * u.double()
    outs = {"PyTorch，舍入两次": F.silu(g) * u,
            "自己写的，舍入一次": kernels.silu_mul(g, u),
            "自己写的，舍入两次": kernels.silu_mul(g, u, twice=True)}
    torch_out = outs["PyTorch，舍入两次"]
    print(f"一、{g.numel():,}对随机数，fp16，以fp64的结果为准")
    print("算法                  平均误差     最大误差   和PyTorch不同")
    for name, out in outs.items():
        err = (out.double() - exact).abs()
        diff = int((out != torch_out).sum())
        print(f"{name:<14}{err.mean().item():>12.3e}"
              f"{err.max().item():>12.3e}{diff:>14,}")
    once = outs["自己写的，舍入一次"].double()
    better = int(((once - exact).abs() < (torch_out.double() - exact).abs())
                 .sum())
    worse = int(((once - exact).abs() > (torch_out.double() - exact).abs())
                .sum())
    print(f"舍入一次比PyTorch更接近fp64的有 {better:,}个，更远的有 {worse:,}个")


def generation():
    tok = M.load_tokenizer()
    ids = tok.encode(PROMPT).ids
    ref = M.generate(M.Model(device="cpu", dtype=torch.float32), ids, N)
    m = M.Model(device="cuda", dtype=torch.float16)
    print(f"\n二、fp16生成{N}个词元，和CPU上的fp32相比")
    for use, twice, name in ((False, False, "PyTorch，舍入两次"),
                             (True, False, "自己写的，舍入一次"),
                             (True, True, "自己写的，舍入两次")):
        M.USE_KERNELS, M.TWICE = use, twice
        out = M.generate(m, ids, N)
        same = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b),
                    N)
        print(f"{name:<14}前{same}个词元相同")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    elementwise()
    generation()


if __name__ == "__main__":
    main()
