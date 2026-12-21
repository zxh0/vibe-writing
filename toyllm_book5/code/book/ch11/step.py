"""全部接回引擎、再合并几处计算以后，一步decode：快了多少。

    python book/ch11/step.py --dtype float16 --context 128

同一个进程里比较四种写法：PyTorch原来的（USE_KERNELS=False）；第10章
的样子；注意力按缓存长度选分工；再合并qkv、gate_up和残差加RMSNorm。
缓存里已有的词元数由--context给。
先用profiler数每步启动多少个kernel，再交替地量ROUNDS轮，每一轮里每种
写法各量一遍平常那样一个一个发的时间、和整步录进CUDA Graph的时间，
最后各取中位数。
每一轮轮换先后顺序，免得总是同一种写法排在第一个。
"""

import argparse

import torch
from torch.profiler import ProfilerActivity, profile

import model as M
from gpu import graph_time, med, rpad, time_host, us

ROUNDS = 5


def count_kernels(step, steps=5):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            step()
        torch.cuda.synchronize()
    cuda = torch.autograd.DeviceType.CUDA
    names = set(M.OPS)
    n = sum(1 for e in prof.events()
            if e.device_type == cuda and e.name not in names)
    return n / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--context", type=int, default=128)
    args = ap.parse_args()
    CONTEXT = args.context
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
    configs = [("PyTorch原来的", False, (False, False)),
               ("第10章", True, (False, False)),
               ("注意力自动选", True, (True, False)),
               ("再合并", True, (True, True))]

    def use(cfg):
        M.USE_KERNELS = cfg[1]
        M.ATTN_AUTO, M.FUSE = cfg[2]
        for _ in range(3):
            step()

    for cfg in configs:
        use(cfg)
        print(f"{cfg[0]}：每步启动 {count_kernels(step):.0f} 个kernel")

    print(f"\n交替量{ROUNDS}轮（每轮每种写法各量30次取中位数）；"
          "每格是一个一个发 / CUDA Graph")
    print("轮    " + "".join(rpad(name, 22) for name, _, _ in configs))
    res = {name: ([], []) for name, _, _ in configs}
    for r in range(ROUNDS):
        for k in range(len(configs)):              # 每一轮轮换先后顺序
            cfg = configs[(r + k) % len(configs)]
            use(cfg)
            res[cfg[0]][0].append(med(time_host(step, "cuda", reps=30)))
            res[cfg[0]][1].append(graph_time(step, "cuda", n=1, reps=30))
        print(f"{r + 1:<6}" + "".join(
            f"{us(e[-1]):>12}{us(g[-1]):>10}" for e, g in res.values()))
    print("中位数" + "".join(f"{us(med(e)):>12}{us(med(g)):>10}"
                            for e, g in res.values()))


if __name__ == "__main__":
    main()
