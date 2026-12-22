"""Triton版的kernel和PyTorch、CUDA版核对。

    python book/ch12/check_triton.py

每个算子都用随机的输入，decode和prefill两种形状，fp32和fp16。每行是和
PyTorch不同的个数、和CUDA版不同的个数，以及和fp64算出的结果比的平均
误差：PyTorch、CUDA版、Triton版各一个。
"""

import torch

import kernels
import model as M
from gpu import pad, rpad

try:
    import triton_kernels as tk
except ImportError:
    raise SystemExit("没有Triton")

EPS = 1e-5


def tables(dtype, T=2048):
    """和model.py建表的算法一样：fp32下算角度，再转成模型的精度。"""
    inv_freq = 1.0 / 100000.0 ** (torch.arange(0, 64, 2).float() / 64)
    angles = torch.outer(torch.arange(T).float(), inv_freq)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().to("cuda", dtype), angles.sin().to("cuda", dtype)


def rows(dtype):
    """逐个给出(名字, PyTorch的结果, CUDA版, Triton版, fp64的结果)。"""
    def rand(*s):
        return torch.randn(*s, device="cuda").to(dtype)

    for T in (1, 128):
        g, u = rand(T, 1536), rand(T, 1536)
        gu = torch.cat((g, u), dim=1)
        truth = M.silu_mul(g.double(), u.double())
        yield (f"silu_mul，{T}行", M.silu_mul(g, u), kernels.silu_mul(g, u),
               tk.silu_mul(g, u), truth)
        yield (f"silu_mul_cat，{T}行", M.silu_mul(g, u),
               kernels.silu_mul_cat(gu), tk.silu_mul_cat(gu), truth)
    cos, sin = tables(dtype)
    for T in (1, 128):
        x = rand(T, 9, 64).transpose(0, 1)
        c, s = cos[:T], sin[:T]
        if T == 1:
            c, s = cos[128:129], sin[128:129]
        truth = M.rope(x.double(), c.double(), s.double())
        yield (f"rope，{T}个词元", M.rope(x, c, s), kernels.rope(x, c, s),
               tk.rope(x, c, s), truth)
    w = torch.rand(576, device="cuda").to(dtype) + 0.5
    for T in (1, 128):
        x, d = rand(T, 576), rand(T, 576)
        yield (f"rms_norm，{T}行", M.rms_norm(x, w, EPS),
               kernels.rms_norm(x, w, EPS, kind="block"),
               tk.rms_norm(x, w, EPS), exact_norm(x, w))
        y = x + d
        yield (f"add_rms_norm，{T}行", M.rms_norm(y, w, EPS),
               kernels.add_rms_norm(x.clone(), d, w, EPS),
               tk.add_rms_norm(x.clone(), d, w, EPS), exact_norm(y, w))
    for T, L in ((1, 129), (128, 128)):
        x = rand(9, T, L) * 8
        a = exact_softmax(x)
        ref, cuda = M.softmax(x, 0.125), kernels.softmax(x, 0.125)
        for name, kind in (("整行一块", "one"), ("在线", "online")):
            yield (f"softmax{name}，({T}, {L})", ref, cuda,
                   tk.softmax(x, 0.125, kind=kind), a)


def exact_norm(x, w):
    x = x.double()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w.double()


def exact_softmax(x):
    s = x.double() * 0.125
    T, L = s.shape[1:]
    if T > 1:
        mask = torch.ones(T, L, dtype=torch.bool, device=s.device)
        s = s.masked_fill(mask.triu(L - T + 1), float("-inf"))
    return torch.softmax(s, dim=-1)


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    torch.manual_seed(0)
    M.USE_KERNELS = False
    for dtype in (torch.float32, torch.float16):
        print(f"\n{str(dtype)[6:]}")
        print(pad("Triton版", 28) + rpad("总数", 9) + rpad("≠PyTorch", 11)
              + rpad("≠CUDA版", 10) + rpad("误差", 7))
        for name, ref, cuda, ours, truth in rows(dtype):
            err = [(o.double() - truth).abs().mean().item()
                   for o in (ref, cuda, ours)]
            print(f"{pad(name, 28)}{ref.numel():>9,}"
                  f"{int((ours != ref).sum()):>11,}"
                  f"{int((ours != cuda).sum()):>10,}   "
                  + " ".join(f"{e:.2e}" for e in err))


if __name__ == "__main__":
    main()
