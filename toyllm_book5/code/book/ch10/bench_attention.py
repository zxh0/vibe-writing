"""量注意力：PyTorch原来的、SDPA、自己写的几种，各要多久。

    python book/ch10/bench_attention.py

每种写法录进CUDA Graph连续调用50次，取平均，量的是GPU上的时间，
不含CPU发kernel的开销。k、v是从更大的KV缓存里切出来的，和引擎里一样。

一、decode：一个查询，缓存里有L个键，L从128到32768。“上限”是把k和v
    各读一遍、按每秒239GB算的时间。fp32和fp16。
二、prefill：T个词元，T从128到2048，带因果掩码。“PyTorch原来的”是第1章
    的写法；“第7章”是其中的softmax换成第7章的kernel。fp32和fp16。
三、SDPA在T4上能用哪些后端，各要多久（fp16）。
四、自己写的参数：decode时每段几个键，prefill时一个block几个查询（fp16）。
"""

import torch
import torch.nn.functional as F

import kernels
import model as M
from gpu import graph_time, pad, rpad, us

H, HKV, D = 9, 3, 64
BW = 239e9


def tensors(T, L, dtype):
    g = torch.Generator(device="cuda").manual_seed(0)

    def r(*s):
        return torch.randn(*s, device="cuda", dtype=dtype, generator=g)

    q = r(H, T, D)
    k = r(HKV, 2 * L, D)[:, :L]                   # KV缓存的切片
    v = r(HKV, 2 * L, D)[:, :L]
    return q, k, v


def pytorch(q, k, v, softmax_ours=False):
    def f():
        M.USE_KERNELS = softmax_ours
        M.PYTORCH_OPS = {"gemm", "attention"}
        out = M.attention(q, k, v)
        M.USE_KERNELS, M.PYTORCH_OPS = True, {"gemm"}
        return out
    return f


def sdpa(q, k, v):
    T = q.shape[1]
    return lambda: F.scaled_dot_product_attention(q, k, v, is_causal=T > 1,
                                                  enable_gqa=True)


def ours(q, k, v, gqa, chunk=256, bq=64):
    return lambda: kernels.attention(q, k, v, 1 / 8, gqa=gqa, chunk=chunk,
                                     bq=bq)


def t(fn):
    try:
        return graph_time(fn, "cuda", n=50, reps=10)
    except Exception:                             # 显存不够之类
        return None


def show(v):
    return f"{us(v):>10}" if v is not None else f"{'-':>10}"


def decode():
    print("一、decode，一个查询，缓存里有L个键")
    names = ["上限", "PyTorch", "SDPA", "一个头", "一组", "分段",
             "分段一组"]
    for dtype in (torch.float32, torch.float16):
        print(f"\n{str(dtype)[6:]}")
        print(rpad("L", 7) + "".join(rpad(n, 10) for n in names))
        for L in (128, 512, 2048, 8192, 32768):
            q, k, v = tensors(1, L, dtype)
            row = [2 * k.numel() * k.element_size() / BW,
                   t(pytorch(q, k, v)), t(sdpa(q, k, v)),
                   t(ours(q, k, v, False, 0)), t(ours(q, k, v, True, 0)),
                   t(ours(q, k, v, False)), t(ours(q, k, v, True))]
            print(rpad(str(L), 7) + "".join(show(x) for x in row))


def prefill():
    print("\n二、prefill，T个词元，带因果掩码")
    names = ["PyTorch", "第7章", "SDPA", "一个头", "一组"]
    for dtype in (torch.float32, torch.float16):
        print(f"\n{str(dtype)[6:]}")
        print(rpad("T", 7) + "".join(rpad(n, 10) for n in names))
        for T in (128, 512, 2048):
            q, k, v = tensors(T, T, dtype)
            row = [t(pytorch(q, k, v)), t(pytorch(q, k, v, True)),
                   t(sdpa(q, k, v)), t(ours(q, k, v, False)),
                   t(ours(q, k, v, True))]
            print(rpad(str(T), 7) + "".join(show(x) for x in row))


def backends():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    print("\n三、SDPA的后端，fp16")
    print(pad("后端", 22) + rpad("decode L=2048", 16)
          + rpad("prefill T=512", 16))
    cases = [tensors(1, 2048, torch.float16), tensors(512, 512, torch.float16)]
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION",
                 "MATH"):
        b = getattr(SDPBackend, name, None)
        row = []
        for q, k, v in cases:
            if b is None:
                row.append("没有")
                continue
            try:
                with sdpa_kernel([b]):
                    fn = sdpa(q, k, v)
                    fn()
                    row.append(us(graph_time(fn, "cuda", n=50, reps=10)))
            except Exception:
                row.append("不支持")
        print(pad(name, 22) + "".join(rpad(x, 16) for x in row))


def params():
    print("\n四、自己写的参数，fp16，一组共用键值")
    q, k, v = tensors(1, 2048, torch.float16)
    print("decode L=2048，每段几个键：")
    for c in (64, 128, 256, 512, 1024, 0):
        name = str(c) if c else "不分段"
        print(f"  {pad(name, 8)}{show(t(ours(q, k, v, True, c)))}")
    q, k, v = tensors(2048, 2048, torch.float16)
    print("prefill T=2048，一个block几个查询：")
    for bq in (32, 64, 128):
        print(f"  {pad(str(bq), 8)}{show(t(ours(q, k, v, True, bq=bq)))}")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    decode()
    prefill()
    backends()
    params()


if __name__ == "__main__":
    main()
