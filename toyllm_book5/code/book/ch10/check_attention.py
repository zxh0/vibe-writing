"""自己写的注意力和PyTorch核对，以fp64为准比误差。

    python book/ch10/check_attention.py

用第0层真实的q、k、v：把128个词元的提示词喂进模型（prefill），再decode
一步，各记下第0层注意力的输入。k和v就是KV缓存的切片，和引擎里一样。
比较的写法：PyTorch原来的（两次矩阵乘法夹一个softmax）；PyTorch自带的
F.scaled_dot_product_attention（SDPA）；自己写的几种。decode时为了让分段
真的发生，每段只放32个键（引擎里是256）。
"""

import torch
import torch.nn.functional as F

import kernels
import model as M
from generate import PROMPT
from gpu import pad

DECODE = [("一个block一个头", False, 0), ("一个block一组", True, 0),
          ("分段", False, 32), ("分段、一组", True, 32)]
PREFILL = [("一个block一个头", False), ("一个block一组", True)]


def captured(dtype):
    """第0层注意力在prefill 128个词元时、和随后decode一步时的输入。"""
    m = M.Model(device="cuda", dtype=dtype)
    ids = M.load_tokenizer().encode(PROMPT * 20).ids[:128]
    seen, orig = [], M.attention

    def attention(q, k, v):
        seen.append((q.clone(), k, v))
        return orig(q, k, v)

    M.USE_KERNELS, M.attention = False, attention
    cache = m.new_cache()
    m.forward(torch.tensor(ids, device="cuda"), cache)
    m.forward(torch.tensor([42], device="cuda"), cache)
    M.attention, M.USE_KERNELS = orig, True
    return seen[0], seen[30]                      # 两次的第0层


def truth(q, k, v):
    """fp64，照定义算。"""
    H, T, d = q.shape
    L = k.shape[1]
    k = k.double().repeat_interleave(H // k.shape[0], dim=0)
    v = v.double().repeat_interleave(H // v.shape[0], dim=0)
    s = q.double() @ k.transpose(1, 2) / d ** 0.5
    mask = torch.ones(T, L, dtype=torch.bool, device=q.device)
    s = s.masked_fill(mask.triu(L - T + 1), float("-inf"))
    return torch.softmax(s, dim=-1) @ v


def compare(title, q, k, v):
    T, L = q.shape[1], k.shape[1]
    ref = truth(q, k, v)
    M.USE_KERNELS = False
    old = M.attention(q, k, v)
    M.USE_KERNELS = True
    sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1,
                                          enable_gqa=True)
    outs = [("PyTorch原来的", old), ("SDPA", sdpa)]
    if T == 1:
        outs += [(n, kernels.attention(q, k, v, 1 / 8, gqa=g, chunk=c))
                 for n, g, c in DECODE]
    else:
        outs += [(n, kernels.attention(q, k, v, 1 / 8, gqa=g))
                 for n, g in PREFILL]
    print(f"\n{str(q.dtype)[6:]}，{title}，q是{tuple(q.shape)}，"
          f"k、v是{tuple(k.shape)}")
    print(pad("算法", 18) + "和PyTorch不同    平均误差    最大误差")
    for n, out in outs:
        diff = int((out != old).sum())
        err = (out.double() - ref).abs()
        print(f"{pad(n, 18)}{diff:>13,}{err.mean().item():>12.2e}"
              f"{err.max().item():>12.2e}")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    for dtype in (torch.float32, torch.float16):
        pre, dec = captured(dtype)
        compare("prefill", *pre)
        compare("decode", *dec)


if __name__ == "__main__":
    main()
