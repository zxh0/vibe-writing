"""Triton写的矩阵乘法和注意力，和PyTorch、CUDA版核对，以fp64为准。

    python book/ch13/check_matmul.py

用第0层真实的输入：把128个词元的提示词喂进模型，再decode一步，记下各个
线性层和注意力的输入。每行是和PyTorch不同的个数，以及PyTorch、CUDA版、
Triton版各自的平均误差。
"""

import torch
import torch.nn.functional as F

import kernels
import model as M
from generate import PROMPT
from gpu import pad, rpad

try:
    import triton_matmul as tm
except ImportError:
    raise SystemExit("没有Triton")


def captured(dtype):
    """第0层各算子的输入，prefill和decode各一次；最后是lm_head的输入。"""
    m = M.Model(device="cuda", dtype=dtype)
    ids = M.load_tokenizer().encode(PROMPT * 20).ids[:128]
    names = {m.w[f"model.layers.0.{k}"].data_ptr(): n for k, n in (
        ("qkv", "qkv"), ("self_attn.o_proj.weight", "o"),
        ("gate_up", "gate_up"), ("mlp.down_proj.weight", "down"))}
    lin, att, orig = {}, [], (M.linear, M.attention, M.lm_head)

    def linear(x, w):
        if w.data_ptr() in names:
            lin[names[w.data_ptr()], x.shape[0]] = (x.clone(), w)
        return orig[0](x, w)

    def attention(q, k, v, length=None):
        att.append((q.clone(), k, v))
        return orig[1](q, k, v, length)

    def lm_head(x, w):
        lin["lm_head", x.shape[0]] = (x.clone(), w)
        return orig[2](x, w)

    M.linear, M.attention, M.lm_head = linear, attention, lm_head
    M.USE_KERNELS = False
    cache = m.new_cache()
    m.forward(torch.tensor(ids, device="cuda"), cache)
    m.forward(torch.tensor([42], device="cuda"), cache)
    M.linear, M.attention, M.lm_head = orig
    return lin, (att[0], att[m.cfg.n_layers])


def exact_attention(q, k, v):
    H, T, d = q.shape
    L, group = k.shape[1], H // k.shape[0]
    k = k.double().repeat_interleave(group, dim=0)
    v = v.double().repeat_interleave(group, dim=0)
    s = q.double() @ k.transpose(1, 2) / d ** 0.5
    mask = torch.ones(T, L, dtype=torch.bool, device=q.device)
    s = s.masked_fill(mask.triu(L - T + 1), float("-inf"))
    return torch.softmax(s, dim=-1) @ v


def report(name, ref, cuda, ours, truth):
    err = "".join(f"{(o.double() - truth).abs().mean().item():>10.2e}"
                  for o in (ref, cuda, ours))
    print(f"{pad(name, 20)}{ref.numel():>10,}"
          f"{int((ours != ref).sum()):>13,}{err}")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    for dtype in (torch.float32, torch.float16):
        lin, att = captured(dtype)
        print(f"\n{str(dtype)[6:]}")
        print(pad("Triton版", 20) + rpad("总数", 10) + rpad("≠PyTorch", 13)
              + rpad("PyTorch", 10) + rpad("CUDA版", 10)
              + rpad("Triton", 10))
        for (name, T), (x, w) in sorted(lin.items(), key=lambda i: i[0][1]):
            one = T == 1
            f = ((kernels.gemv, tm.gemv) if one else (kernels.gemm, tm.gemm))
            report(f"{name}，{T}个词元", F.linear(x, w), f[0](x, w),
                   f[1](x, w), x.double() @ w.double().t())
        x, w = lin["qkv", 128]
        x = x[:9]                                      # 不满一块
        report("qkv，9个词元", F.linear(x, w), kernels.gemm(x, w),
               tm.gemm(x, w), x.double() @ w.double().t())
        M.USE_KERNELS = False
        for q, k, v in att:
            T = q.shape[1]
            cuda = kernels.attention(q, k, v, 1 / 8, gqa=False,
                                     chunk=64 if T == 1 else 0)
            ours = tm.attention(q, k, v, 1 / 8)
            report(f"注意力，{T}个词元", M.attention(q, k, v), cuda, ours,
                   exact_attention(q, k, v))
            if T == 1:                                 # 长度放在显存里
                n = torch.tensor([k.shape[1]], dtype=torch.int32,
                                 device="cuda")
                again = tm.attention(q, k, v, 1 / 8, length=n)
                print("  长度放在显存里，和上一行不同的个数："
                      f"{int((again != ours).sum())}")


if __name__ == "__main__":
    main()
