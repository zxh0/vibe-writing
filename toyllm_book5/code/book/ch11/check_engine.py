"""全部接回引擎以后，生成的文字还和第1章一样吗？

    python book/ch11/check_engine.py

fp32和fp16，四种写法：PyTorch原来的（第1章的引擎）；第10章的样子（不合并，
注意力按组、每段256个键）；本章的默认（合并，注意力按缓存长度选）；本章
的默认，decode录进CUDA Graph（generate_graph）。每种都生成60个词元，看和
CPU上的fp32、和GPU上PyTorch原来的写法各有前几个相同；不用CUDA Graph的，
再比decode第一步的logits和PyTorch原来的写法差多少。最后把CPU fp32和
fp32 CUDA Graph生成的文字都印出来。
"""

import torch

import model as M
from generate import PROMPT
from gpu import pad

N = 60


def same_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))


def setup(use, fuse, auto):
    M.USE_KERNELS, M.FUSE, M.ATTN_AUTO = use, fuse, auto


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    tok = M.load_tokenizer()
    ids = tok.encode(PROMPT).ids
    cpu = M.generate(M.Model(device="cpu", dtype=torch.float32), ids, N)
    configs = [("PyTorch原来的", (False, False, False), False),
               ("第10章", (True, False, False), False),
               ("本章", (True, True, True), False),
               ("本章，CUDA Graph", (True, True, True), True)]
    print(f"生成{N}个词元；logits是decode第一步的，和PyTorch原来的写法比")
    print("精度     写法              和CPU fp32相同  和PyTorch相同  "
          "logits最大差")
    texts = {}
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
            texts[(dtype, name)] = out
            print(f"{str(dtype)[6:]:<9}{pad(name, 18)}"
                  f"{same_prefix(out, cpu):>12}{same_prefix(out, ref):>14}"
                  f"{diff:>14}")
    setup(True, True, True)
    for title, out in (("CPU fp32", cpu),
                       ("GPU fp32，CUDA Graph",
                        texts[(torch.float32, "本章，CUDA Graph")])):
        print(f"\n{title}：")
        print(tok.decode(out))


if __name__ == "__main__":
    main()
