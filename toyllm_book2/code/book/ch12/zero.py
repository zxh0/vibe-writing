"""第十二章 · 把优化器状态切开：手写ZeRO第1阶段

数据并行里，每个进程都存着一整份AdamW的m和v，一模一样，白白占内存。
ZeRO第1阶段把它们切开：每个参数只归一个进程管，只有它存这个参数的
m和v、只有它做更新，更新完再把新的参数广播给其他进程。

    1. 反向以后，梯度照样all-reduce，每个进程都拿到平均梯度
    2. 每个进程只更新归自己管的参数
    3. 每个参数由它的主人广播出去，大家的参数又一样了

两个进程在CPU上各训5步，和每个进程都存一整份状态的普通做法比：参数
逐位相同，每个进程的优化器状态少了一半。真正的实现第1步用
reduce-scatter，每个进程只收自己那份梯度，通信量和all-reduce一样；
这里为了好懂，直接all-reduce。

运行（在CPU上，二三十秒）：
    cd code
    uv run python book/ch12/zero.py
"""

import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from config import Config
from model import LLM

WORLD, B, T, STEPS = 2, 4, 128, 5


def batches():
    """每一步整批2B条随机序列，每个进程各取自己那一半。"""
    gen = torch.Generator().manual_seed(1)
    for _ in range(STEPS):
        ids = torch.randint(0, 8192, (WORLD * B, T + 1), generator=gen)
        yield ids[:, :-1], ids[:, 1:]


def new_model():
    torch.manual_seed(0)
    return LLM(Config())


def owners(params, world):
    """把参数分给各个进程：从大到小，每次交给目前管得最少的那个进程。"""
    load, owner = [0] * world, {}
    for i in sorted(range(len(params)), key=lambda i: -params[i].numel()):
        r = load.index(min(load))
        owner[i] = r
        load[r] += params[i].numel()
    return [owner[i] for i in range(len(params))]


def all_reduce_grads(model):
    for p in model.parameters():
        dist.all_reduce(p.grad)
        p.grad /= WORLD


def train(rank, sharded):
    model = new_model()
    params = list(model.parameters())
    owner = owners(params, WORLD)
    mine = [p for p, r in zip(params, owner) if r == rank]
    opt = torch.optim.AdamW(mine if sharded else params, lr=1e-3,
                            foreach=False)
    rows = slice(rank * B, (rank + 1) * B)
    for x, y in batches():
        # 清梯度要清整个模型：分片时opt只认识自己那份参数，
        # opt.zero_grad()清不到别人管的，它们的梯度会一步步累加下去。
        model.zero_grad()
        model(x[rows], y[rows])[1].backward()
        all_reduce_grads(model)
        opt.step()                          # 分片时只更新自己的参数
        if sharded:
            for p, r in zip(params, owner):
                dist.broadcast(p.data, src=r)
    state = sum(s["exp_avg"].numel() + s["exp_avg_sq"].numel()
                for s in opt.state.values())
    return model, state


def worker(rank):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29513"
    os.environ.setdefault("GLOO_SOCKET_IFNAME",
                          "lo0" if sys.platform == "darwin" else "lo")
    torch.set_num_threads(4)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    plain, plain_state = train(rank, sharded=False)
    zero, zero_state = train(rank, sharded=True)
    same = all(torch.equal(p, q) for p, q in
               zip(plain.parameters(), zero.parameters()))
    flags = [None] * WORLD
    dist.all_gather_object(flags, (same, plain_state, zero_state))
    if rank == 0:
        n = sum(p.numel() for p in plain.parameters())
        print(f"参数 {n:,} 个，{WORLD}个进程各训{STEPS}步")
        for r, (ok, a, b) in enumerate(flags):
            print(f"进程{r}：优化器状态 {a:,} → {b:,} 个数，"
                  f"参数和不分片时逐位相同：{ok}")
    dist.destroy_process_group()


def main():
    mp.spawn(worker, nprocs=WORLD)


if __name__ == "__main__":
    main()
