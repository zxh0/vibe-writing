"""注意力换成自己写的以后，一次prefill快了多少。

    python book/ch10/prefill.py --dtype float16

同一个进程里比较三种写法：PyTorch原来的（USE_KERNELS=False）；前几章的
kernel，注意力仍是两次矩阵乘法夹一个softmax；再换上自己写的注意力。
线性层都走cuBLAS。提示词是T个随机的词元，T = 128、512、1024。每种写法
量30次prefill（每次都从空的KV缓存开始），取中位数；交替量5轮，每一轮
轮换先后顺序。只量平常那样一个一个发的时间，不用CUDA Graph。
"""

import argparse

import torch

import model as M
from gpu import med, rpad, time_host, us

ROUNDS = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    m = M.Model(device="cuda", dtype=getattr(torch, args.dtype))
    configs = [("PyTorch原来的", False, set()),
               ("注意力分三步", True, {"gemm", "attention"}),
               ("一个注意力kernel", True, {"gemm"})]
    g = torch.Generator().manual_seed(0)
    print(f"cuda，{args.dtype}，一次prefill，交替量{ROUNDS}轮取中位数")
    print(rpad("词元数", 8) + "".join(rpad(c[0], 16) for c in configs))
    for T in (128, 512, 1024):
        ids = torch.randint(0, m.cfg.vocab, (T,), generator=g).cuda()

        def prefill():
            m.forward(ids, m.new_cache())

        res = {c[0]: [] for c in configs}
        for r in range(ROUNDS):
            for k in range(len(configs)):
                name, use, skip = configs[(r + k) % len(configs)]
                M.USE_KERNELS, M.PYTORCH_OPS = use, skip
                prefill()
                res[name].append(med(time_host(prefill, "cuda", reps=30)))
        print(rpad(str(T), 8) + "".join(f"{us(med(v)):>16}"
                                       for v in res.values()))


if __name__ == "__main__":
    main()
