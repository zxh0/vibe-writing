"""decode的注意力，缓存多长时该怎样分工。

    python book/ch11/bench_split.py

缓存里有L个键，L从32到2048，比较四种分工：一个block一个头、不分段；
一个头、每段64个键；一组、不分段；一组、每段64个键。最后一列是录进
CUDA Graph时引擎用的写法：k、v传整个缓存（2048个位置），长度放在显存
里，按组、每段64个键，大部分段一个键也没有，直接退出。每格是录进CUDA
Graph连续调用50次的平均时间。fp32和fp16。
"""

import torch

import kernels
from gpu import graph_time, rpad, us

CONFIGS = [("一个头", False, 0), ("一个头64", False, 64),
           ("一组", True, 0), ("一组64", True, 64)]


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    for dtype in (torch.float32, torch.float16):
        g = torch.Generator(device="cuda").manual_seed(0)
        cache = torch.randn(3, 2048, 64, device="cuda", dtype=dtype,
                            generator=g)
        q = torch.randn(9, 1, 64, device="cuda", dtype=dtype, generator=g)
        print(f"\n{str(dtype)[6:]}")
        print(rpad("L", 7) + "".join(rpad(n, 11) for n, _, _ in CONFIGS)
              + rpad("长度在显存里", 14))
        for L in (32, 64, 128, 256, 512, 1024, 2048):
            kv = cache[:, :L]
            row = [graph_time(lambda: kernels.attention(
                q, kv, kv, 1 / 8, gqa=gqa, chunk=c), "cuda", n=50, reps=10)
                for _, gqa, c in CONFIGS]
            length = torch.tensor([L], device="cuda", dtype=torch.int32)
            row.append(graph_time(lambda: kernels.attention(
                q, cache, cache, 1 / 8, gqa=True, chunk=64, length=length),
                "cuda", n=50, reps=10))
            print(rpad(str(L), 7) + "".join(f"{us(t):>11}" for t in row[:-1])
                  + f"{us(row[-1]):>14}")


if __name__ == "__main__":
    main()
