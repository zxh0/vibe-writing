"""换上自己写的silu_mul以后，一步decode：kernel少了几个，快了多少。

    python book/ch04/step.py --dtype float16

同一个进程里，USE_KERNELS分别设成False（第一章原来的写法）和True
（换上自己写的kernel），各量一遍：每步启动多少个kernel（用profiler数），
平常那样一个一个发要多久，整步录进CUDA Graph要多久。
"""

import argparse

import torch
from torch.profiler import ProfilerActivity, profile

import model as M
from gpu import graph_time, med, time_host, us

CONTEXT = 128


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
    print("silu_mul        每步kernel    一个一个发    CUDA Graph")
    for use, name in ((False, "PyTorch原来的"), (True, "自己写的")):
        M.USE_KERNELS = use
        for _ in range(3):
            step()
        n = count_kernels(step)
        eager = med(time_host(step, "cuda", reps=30))
        graph = graph_time(step, "cuda", n=1, reps=30)
        print(f"{name:<12}{n:>12.0f}{us(eager):>14}{us(graph):>14}")


if __name__ == "__main__":
    main()
