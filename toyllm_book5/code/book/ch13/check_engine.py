"""引擎里的kernel全部换成Triton写的以后，生成的文字还一样吗？

    python book/ch13/check_engine.py

fp32和fp16，四种写法：PyTorch原来的；全用CUDA（第11章的引擎）；全用
Triton；全用Triton，decode录进CUDA Graph。每种都生成60个词元，看和
CPU上的fp32、和GPU上PyTorch原来的写法各有前几个相同；不用CUDA Graph的，
再比decode第一步的logits和PyTorch原来的写法差多少。
"""

import torch

import model as M
from generate import PROMPT
from gpu import pad

N = 60


def same_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))


def setup(use, triton_ops):
    M.USE_KERNELS, M.FUSE, M.TRITON_OPS = use, use, triton_ops


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    tok = M.load_tokenizer()
    ids = tok.encode(PROMPT).ids
    cpu = M.generate(M.Model(device="cpu", dtype=torch.float32), ids, N)
    ops = M.TRITON_OPS
    configs = [("PyTorch原来的", (False, set()), False),
               ("全用CUDA", (True, set()), False),
               ("全用Triton", (True, ops), False),
               ("Triton，CUDA Graph", (True, ops), True)]
    print(f"生成{N}个词元；logits是decode第一步的，和PyTorch原来的写法比")
    print("精度     写法              和CPU fp32相同  和PyTorch相同  "
          "logits最大差")
    for dtype in (torch.float32, torch.float16):
        m = M.Model(device="cuda", dtype=dtype)
        x = torch.tensor(ids, device="cuda")
        ref = ref_logits = None
        for name, cfg, graph in configs:
            setup(*cfg)
            if graph:
                out, diff = M.generate_graph(m, ids, N), "-"
            else:
                out = M.generate(m, ids, N)
                cache = m.new_cache()
                m.forward(x, cache)
                one = torch.tensor([42], device="cuda")
                logits = m.forward(one, cache)[-1].float()
                if ref_logits is None:
                    ref_logits = logits
                diff = f"{(logits - ref_logits).abs().max().item():.3e}"
            ref = ref or out
            print(f"{str(dtype)[6:]:<9}{pad(name, 19)}"
                  f"{same_prefix(out, cpu):>12}{same_prefix(out, ref):>14}"
                  f"{diff:>14}")


if __name__ == "__main__":
    main()
