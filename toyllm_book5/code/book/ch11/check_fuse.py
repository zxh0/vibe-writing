"""合并以后的几个kernel，和合并前逐个调用的结果比，看是不是逐位相同。

    python book/ch11/check_fuse.py

一、add_rms_norm：和“先加、再用第6章block写法的rms_norm”比。
二、silu_mul_cat：和把gate、up切开再调silu_mul比。
三、q、k、v合成一个线性层：decode（矩阵乘向量）和prefill（cuBLAS）各比一次。
四、注意力：缓存长度放在显存里、k和v传整个缓存，和传切片比。
五、decode注意力的几种分工，和第10章引擎的默认（按组、每段256个键）比。
数据都是第0层真实的权重，输入是随机的；fp32和fp16。
"""

import torch
import torch.nn.functional as F

import kernels
import model as M
from gpu import pad


def show(name, a, b):
    n = int((a != b).sum())
    err = (a.float() - b.float()).abs().max().item()
    print(f"  {pad(name, 34)}{n:>8,} / {a.numel():<10,}{err:.2e}")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    print("每行：和合并前不同的个数 / 总数，最大差")
    for dtype in (torch.float32, torch.float16):
        m = M.Model(device="cuda", dtype=dtype)
        w, p = m.w, "model.layers.0."
        g = torch.Generator(device="cuda").manual_seed(0)

        def r(*s):
            return torch.randn(*s, device="cuda", dtype=dtype, generator=g)

        print(f"\n{str(dtype)[6:]}")
        wn = w[p + "post_attention_layernorm.weight"]
        for T in (1, 128):
            x, d = r(T, 576), r(T, 576)
            ref = kernels.rms_norm(x + d, wn, 1e-5, kind="block")
            x2 = x.clone()
            out = kernels.add_rms_norm(x2, d, wn, 1e-5)
            show(f"add_rms_norm，{T}行", out, ref)
            show(f"add_rms_norm原地更新的x，{T}行", x2, x + d)
        gu = r(128, 3072)
        show("silu_mul_cat，128行", kernels.silu_mul_cat(gu),
             kernels.silu_mul(gu[:, :1536], gu[:, 1536:]))
        for T in (1, 128):
            h = r(T, 576)
            M.USE_KERNELS, M.PYTORCH_OPS = True, {"gemm"}
            fused = M.linear(h, w[p + "qkv"])
            sep = torch.cat([M.linear(h, w[p + f"self_attn.{n}_proj.weight"])
                             for n in "qkv"], dim=1)
            show(f"q、k、v合成一个，{T}个词元", fused, sep)
        cache = r(3, 2048, 64)
        q = r(9, 1, 64)
        L = torch.tensor([300], device="cuda", dtype=torch.int32)
        sl = cache[:, :300]
        show("注意力，长度在显存里",
             kernels.attention(q, cache, cache, 1 / 8, gqa=True, chunk=64,
                               length=L),
             kernels.attention(q, sl, sl, 1 / 8, gqa=True, chunk=64))
        ref = kernels.attention(q, sl, sl, 1 / 8, gqa=True, chunk=256)
        for name, gqa, chunk in (("一个头、不分段", False, 0),
                                 ("一组、每段64个键", True, 64)):
            show(f"注意力{name}", kernels.attention(
                q, sl, sl, 1 / 8, gqa=gqa, chunk=chunk), ref)


if __name__ == "__main__":
    main()
