"""自己写的五种矩阵乘矩阵和PyTorch（cuBLAS）核对，以fp64为准比误差。

    python book/ch09/check_gemm.py

用第0层真实的权重和真实的输入：把一段128个词元的提示词喂进模型，记下
第0层各个线性层的输入，加上lm_head。fp32只比CUDA核心上的三种，fp16再
加上两种Tensor Core的。最后用9个词元（不是64的倍数）再核对一次，看补0行
的办法对不对。
"""

import torch
import torch.nn.functional as F

import kernels
import model as M
from generate import PROMPT
from gpu import pad

NAMES = {"self_attn.q_proj": "q", "self_attn.k_proj": "k",
         "mlp.gate_proj": "gate", "mlp.down_proj": "down"}
KINDS = [("朴素", "naive"), ("分块", "tiled"), ("两级分块", "reg"),
         ("Tensor Core", "wmma"), ("Tensor Core分块", "wmma_tiled")]


def captured(dtype, n):
    """prefill n个词元时第0层各个线性层的输入和权重，再加上lm_head的。"""
    m = M.Model(device="cuda", dtype=dtype)
    ids = M.load_tokenizer().encode(PROMPT * 20).ids[:n]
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

    M.USE_KERNELS, M.linear, M.lm_head = False, linear, lm_head
    m.forward(torch.tensor(ids, device="cuda"), m.new_cache())
    M.linear, M.lm_head = orig_linear, orig_head
    return [(k, *seen[k]) for k in ("q", "k", "gate", "down", "lm_head")]


def compare(name, x, w):
    truth = x.double() @ w.double().T
    ref = F.linear(x, w)
    kinds = KINDS if x.dtype == torch.float16 else KINDS[:3]
    print(f"\n{str(x.dtype)[6:]}，{name}，({x.shape[0]}, {x.shape[1]})"
          f"乘({w.shape[0]}, {w.shape[1]})的转置")
    print(pad("算法", 18) + "和PyTorch不同    平均误差    最大误差")
    outs = [("PyTorch（cuBLAS）", ref)]
    outs += [(n, kernels.gemm(x, w, kind=k)) for n, k in kinds]
    for n, out in outs:
        diff = int((out != ref).sum())
        err = (out.double() - truth).abs()
        print(f"{pad(n, 18)}{diff:>13,}{err.mean().item():>12.2e}"
              f"{err.max().item():>12.2e}")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    for dtype in (torch.float32, torch.float16):
        for name, x, w in captured(dtype, 128):
            compare(name, x, w)
    print("\n9个词元，不是64的倍数：")
    for dtype in (torch.float32, torch.float16):
        name, x, w = captured(dtype, 9)[2]
        compare(name, x, w)


if __name__ == "__main__":
    main()
