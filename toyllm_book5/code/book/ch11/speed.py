"""从头到尾生成一段文字，每秒能生成多少个词元。

    python book/ch11/speed.py --dtype float16

三种写法：PyTorch原来的；本章的kernel，平常那样一个一个发；本章的
kernel，decode的每一步重放CUDA Graph（generate_graph）。先生成1个词元
（只有prefill），再生成N个，两者相减除以N - 1，就是decode每个词元的时间。
每种量3次取中位数。CUDA Graph那一行，prefill一列里还含着录图的时间。
最后和第3章算出的上限比：fp16一步1.145毫秒，fp32一步
2.290毫秒，那是把权重和KV缓存各读一遍、按每秒239GB算的。
"""

import argparse

import torch

import model as M
from generate import PROMPT
from gpu import med, pad, time_host

N = 201
BOUND = {"float16": 1.145e-3, "float32": 2.290e-3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    m = M.Model(device="cuda", dtype=getattr(torch, args.dtype))
    ids = M.load_tokenizer().encode(PROMPT).ids
    configs = [("PyTorch原来的", False, M.generate),
               ("本章", True, M.generate),
               ("本章，CUDA Graph", True, M.generate_graph)]
    bound = BOUND[args.dtype]
    print(f"cuda，{args.dtype}，提示词{len(ids)}个词元，生成{N}个，"
          "量3次取中位数")
    print(pad("写法", 20) + "  prefill      每个词元     每秒词元   上限的几倍")
    for name, use, gen in configs:
        M.USE_KERNELS, M.FUSE = use, use       # PyTorch原来的不合并
        gen(m, ids, 2)                                  # 预热，也编译
        t1 = med(time_host(lambda: gen(m, ids, 1), "cuda", reps=3, warmup=0))
        tn = med(time_host(lambda: gen(m, ids, N), "cuda", reps=3, warmup=0))
        per = (tn - t1) / (N - 1)
        print(f"{pad(name, 20)}{t1 * 1e3:>8.2f}ms{per * 1e3:>10.3f}ms"
              f"{1 / per:>12.0f}{per / bound:>12.1f}")


if __name__ == "__main__":
    main()
