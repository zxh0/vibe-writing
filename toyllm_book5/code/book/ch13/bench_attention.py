"""注意力：PyTorch原来的、SDPA、CUDA版、Triton版，各要多久。

    python book/ch13/bench_attention.py

和第10章一样，时间用CUDA Graph量，k、v是从更大的缓存里切出来的。
一、decode，一个查询，缓存里有L个键。“上限”是把k、v各读一遍、按每秒
    239GB算的时间。CUDA版取第11章量出来最好的分法：一个block一个头、
    每段64个键，和Triton版一样。
二、prefill，T个词元，带因果掩码。
三、Triton版prefill的块：一块几个查询BQ，几个键BL（fp16，T=512）。
"""

import torch
import torch.nn.functional as F

import kernels
import model as M
from gpu import graph_time, pad, rpad, us

try:
    import triton_matmul as tm
except ImportError:
    raise SystemExit("没有Triton")

H, HKV, D = 9, 3, 64


def tensors(T, L, dtype):
    g = torch.Generator(device="cuda").manual_seed(0)

    def r(*s):
        return torch.randn(*s, device="cuda", dtype=dtype, generator=g)

    return r(H, T, D), r(HKV, 2 * L, D)[:, :L], r(HKV, 2 * L, D)[:, :L]


def ways(q, k, v):
    T = q.shape[1]
    return (lambda: M.attention(q, k, v),
            lambda: F.scaled_dot_product_attention(
                q, k, v, is_causal=T > 1, enable_gqa=True),
            lambda: kernels.attention(q, k, v, 1 / 8, gqa=T > 1, chunk=64),
            lambda: tm.attention(q, k, v, 1 / 8))


def t(fn, n=20):
    try:
        return us(graph_time(fn, "cuda", n=n, reps=10))
    except Exception:                                  # 显存不够之类
        return "-"


NAMES = ("PyTorch", "SDPA", "CUDA版", "Triton版")


def decode():
    print("一、decode，一个查询，缓存里有L个键")
    for dtype in (torch.float32, torch.float16):
        print(f"\n{str(dtype)[6:]}")
        print(rpad("L", 7) + rpad("上限", 10)
              + "".join(rpad(n, 10) for n in NAMES))
        for L in (128, 512, 2048, 8192):
            q, k, v = tensors(1, L, dtype)
            bound = 2 * k.numel() * k.element_size() / 239e9
            print(f"{L:>7}{us(bound):>10}"
                  + "".join(f"{t(f):>10}" for f in ways(q, k, v)))


def prefill():
    print("\n二、prefill，T个词元，带因果掩码")
    for dtype in (torch.float32, torch.float16):
        print(f"\n{str(dtype)[6:]}")
        print(rpad("T", 7) + "".join(rpad(n, 10) for n in NAMES))
        for T in (128, 512, 2048):
            q, k, v = tensors(T, T, dtype)
            print(f"{T:>7}" + "".join(
                f"{t(f, n=5):>10}" for f in ways(q, k, v)), flush=True)


def blocks():
    print("\n三、Triton版prefill的块，fp16，T=512")
    print(pad("BQ", 6) + "".join(rpad(f"BL={b}", 10) for b in (16, 32, 64)))
    q, k, v = tensors(512, 512, torch.float16)
    for bq in (16, 32, 64, 128):
        print(f"{bq:<6}" + "".join(
            f"{t(lambda: tm.attention(q, k, v, 1 / 8, bl=bl, bq=bq), 5):>10}"
            for bl in (16, 32, 64)), flush=True)


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    M.USE_KERNELS = False                              # 供PyTorch的写法用
    decode()
    prefill()
    blocks()


if __name__ == "__main__":
    main()
