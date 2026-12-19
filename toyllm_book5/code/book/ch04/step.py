"""换上自己写的silu_mul以后，一步decode：kernel少了几个，快了多少。

    python book/ch04/step.py --dtype float16

同一个进程里，USE_KERNELS分别设成False（第一章原来的写法）和True
（换上自己写的kernel）。先用profiler数每步启动多少个kernel，再交替地
量ROUNDS轮：每一轮里两种写法各量一遍平常那样一个一个发的时间、和整步
录进CUDA Graph的时间。Colab的机器时快时慢，交替着量，两种写法遇到的
快慢才差不多，最后各取所有轮的中位数。
"""

import argparse

import torch
from torch.profiler import ProfilerActivity, profile

import model as M
from gpu import graph_time, med, time_host, us

CONTEXT = 128
ROUNDS = 5


def count_kernels(step, steps=5):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            step()
        torch.cuda.synchronize()
    cuda = torch.autograd.DeviceType.CUDA
    names = {"silu_mul"} | set(M.OPS)
    n = sum(1 for e in prof.events()
            if e.device_type == cuda and e.name not in names)
    return n / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    m = M.Model(device="cuda", dtype=getattr(torch, args.dtype))
    cache = m.new_cache()
    g = torch.Generator().manual_seed(0)
    m.forward(torch.randint(0, m.cfg.vocab, (CONTEXT,), generator=g).cuda(),
              cache)
    one = torch.tensor([42], device="cuda")

    def step():
        cache.length = CONTEXT
        m.forward(one, cache)

    print(f"cuda，{args.dtype}，decode一步，缓存里已有{CONTEXT}个词元")
    configs = ((False, "PyTorch原来的"), (True, "自己写的"))
    for use, name in configs:
        M.USE_KERNELS = use
        for _ in range(3):
            step()
        print(f"{name}：每步启动 {count_kernels(step):.0f} 个kernel")

    print(f"\n交替量{ROUNDS}轮（每轮每种写法各量30次取中位数）")
    print("轮    PyTorch原来的              自己写的")
    print("      一个一个发  CUDA Graph     一个一个发  CUDA Graph")
    res = {use: ([], []) for use, _ in configs}
    for r in range(ROUNDS):
        row = f"{r + 1:<4}"
        for use, _ in configs:
            M.USE_KERNELS = use
            for _ in range(3):
                step()
            eager = med(time_host(step, "cuda", reps=30))
            graph = graph_time(step, "cuda", n=1, reps=30)
            res[use][0].append(eager)
            res[use][1].append(graph)
            row += f"{us(eager):>12}{us(graph):>12}   "
        print(row)
    print("中位数" + "".join(f"{us(med(e)):>10}{us(med(g)):>12}   "
                            for e, g in res.values()))


if __name__ == "__main__":
    main()
