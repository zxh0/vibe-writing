"""decode时的线性层也换成自己写的以后，引擎的结果还对吗？

    python book/ch08/check_engine.py

fp32和fp16，三种写法：PyTorch原来的；自己写的、照PyTorch舍入（EXACT）；
自己写的、默认。每种都生成60个词元，看和CPU上的fp32、和GPU上PyTorch
原来的写法各有前几个相同，以及prefill以后decode第一步的logits和PyTorch
原来的写法差多少。EXACT只管得了silu_mul和rope，其余几个kernel求和的顺序
和PyTorch不同，所以EXACT的logits也不和PyTorch逐位相同。prefill时线性层
仍走cuBLAS，decode时用的是自己写的矩阵乘向量，所以这一章改看decode
第一步的logits。
"""

import torch

import model as M
from generate import PROMPT
from gpu import pad

N = 60


def same_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    tok = M.load_tokenizer()
    ids = tok.encode(PROMPT).ids
    cpu = M.generate(M.Model(device="cpu", dtype=torch.float32), ids, N)
    print(f"生成{N}个词元；logits是decode第一步的，和PyTorch原来的写法比")
    print("精度     写法          和CPU fp32相同  和PyTorch相同  "
          "logits最大差")
    for dtype in (torch.float32, torch.float16):
        m = M.Model(device="cuda", dtype=dtype)
        x = torch.tensor(ids, device="cuda")
        res = {}
        for use, exact, name in ((False, False, "PyTorch原来的"),
                                 (True, True, "自己写的EXACT"),
                                 (True, False, "自己写的默认")):
            M.USE_KERNELS, M.EXACT = use, exact
            cache = m.new_cache()
            m.forward(x, cache)
            one = torch.tensor([42], device="cuda")
            logits = m.forward(one, cache)[-1].float()
            res[name] = (M.generate(m, ids, N), logits)
            out, ref = res[name][0], res["PyTorch原来的"][0]
            diff = (logits - res["PyTorch原来的"][1]).abs().max().item()
            print(f"{str(dtype)[6:]:<9}{pad(name, 14)}"
                  f"{same_prefix(out, cpu):>12}{same_prefix(out, ref):>14}"
                  f"{diff:>14.3e}")


if __name__ == "__main__":
    main()
