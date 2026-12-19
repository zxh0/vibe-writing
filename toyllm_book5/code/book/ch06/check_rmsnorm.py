"""自己写的三种RMSNorm和PyTorch核对：差多少，离精确的答案有多远。

    python book/ch06/check_rmsnorm.py

decode（1行）和prefill（128行）两种形状，fp32和fp16，每行576个数。
输入用真实的激活：把提示词喂进模型，取第0层第一个RMSNorm的输入，
复制或截取到需要的行数，权重用第0层真实的权重。以fp64算出的结果为准。
三种kernel求和的顺序各不相同，和PyTorch的顺序也不同，所以这一回不再
追求逐位相同，而是看误差的大小。
"""

import torch

import kernels
import model as M
from generate import PROMPT
from gpu import pad

KINDS = [("一个线程一行", "serial"), ("一个block一行", "block"),
         ("一个warp一行", "warp")]


def activations(dtype):
    """第0层第一个RMSNorm的真实输入和权重。"""
    m = M.Model(device="cuda", dtype=dtype)
    ids = M.load_tokenizer().encode(PROMPT * 20).ids[:128]
    x = M.embedding(torch.tensor(ids, device="cuda"),
                    m.w["model.embed_tokens.weight"])
    return x, m.w["model.layers.0.input_layernorm.weight"], m.cfg.eps


def compare(x, w, eps):
    truth = x.double() * torch.rsqrt(
        x.double().pow(2).mean(-1, keepdim=True) + eps) * w.double()
    M.USE_KERNELS = False
    ref = M.rms_norm(x, w, eps)
    outs = [("PyTorch", ref)]
    outs += [(name, kernels.rms_norm(x, w, eps, kind=k)) for name, k in KINDS]
    print(pad("算法", 16) + "和PyTorch不同    平均误差    最大误差")
    for name, out in outs:
        diff = int((out != ref).sum())
        err = (out.double() - truth).abs()
        print(f"{pad(name, 16)}{diff:>13,}{err.mean().item():>12.2e}"
              f"{err.max().item():>12.2e}")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    for dtype in (torch.float32, torch.float16):
        x, w, eps = activations(dtype)
        for T in (1, 128):
            print(f"\n{str(dtype)[6:]}，({T}, 576)，一共{T * 576:,}个数")
            compare(x[-T:].contiguous(), w, eps)


if __name__ == "__main__":
    main()
