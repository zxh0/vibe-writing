"""自己写的三种矩阵乘向量和PyTorch（cuBLAS）核对，以fp64为准比误差。

    python book/ch08/check_gemv.py

用第0层真实的权重和真实的输入（提示词喂进模型，记下第0层各个线性层
decode一步时的输入），五个形状：q、k、gate、down，以及lm_head；fp32和
fp16。三种kernel求和的顺序和cuBLAS都不同，不追求逐位相同。
"""

import torch
import torch.nn.functional as F

import kernels
import model as M
from generate import PROMPT
from gpu import pad

KINDS = [("一个线程一个输出", "thread"), ("一个warp一个输出", "warp"),
         ("一个warp、向量化", "vec")]
NAMES = {"self_attn.q_proj": "q", "self_attn.k_proj": "k",
         "mlp.gate_proj": "gate", "mlp.down_proj": "down"}


def captured(dtype):
    """decode一步时第0层各个线性层的输入和权重，再加上lm_head的。"""
    m = M.Model(device="cuda", dtype=dtype)
    ids = M.load_tokenizer().encode(PROMPT).ids
    by_ptr = {t.data_ptr(): k for k, t in m.w.items()}
    seen, orig_linear, orig_head = {}, M.linear, M.lm_head

    def linear(x, w):
        name = by_ptr.get(w.data_ptr(), "")
        for key, short in NAMES.items():
            if name == f"model.layers.0.{key}.weight":
                seen[short] = (x.clone(), w)
        return orig_linear(x, w)

    def lm_head(x, w):
        seen["lm_head"] = (x.clone(), w)
        return orig_head(x, w)

    M.USE_KERNELS = False
    cache = m.new_cache()
    m.forward(torch.tensor(ids, device="cuda"), cache)
    M.linear, M.lm_head = linear, lm_head
    m.forward(torch.tensor([42], device="cuda"), cache)   # decode一步
    M.linear, M.lm_head = orig_linear, orig_head
    return [(k, *seen[k]) for k in ("q", "k", "gate", "down", "lm_head")]


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    for dtype in (torch.float32, torch.float16):
        for name, x, w in captured(dtype):
            truth = x.double() @ w.double().T
            ref = F.linear(x, w)
            print(f"\n{str(dtype)[6:]}，{name}，"
                  f"({w.shape[0]}, {w.shape[1]})乘向量")
            print(pad("算法", 20) + "和PyTorch不同    平均误差    最大误差")
            outs = [("PyTorch（cuBLAS）", ref)]
            outs += [(n, kernels.gemv(x, w, kind=k)) for n, k in KINDS]
            for n, out in outs:
                diff = int((out != ref).sum())
                err = (out.double() - truth).abs()
                print(f"{pad(n, 20)}{diff:>13,}{err.mean().item():>12.2e}"
                      f"{err.max().item():>12.2e}")


if __name__ == "__main__":
    main()
