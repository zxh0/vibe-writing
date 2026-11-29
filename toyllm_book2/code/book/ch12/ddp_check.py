"""第十二章 · 数据并行：两个进程，各算一半，梯度加起来

在CPU上开两个进程，假装是两张卡。三种做法训同样的5步，最后比参数：

    一个进程    整批2B条序列，一次算完（参照）
    手写        每个进程算自己的B条，反向以后对每个参数的梯度做一次
                all-reduce：两个进程的梯度加起来、除以2，再各自更新
    DDP         torch的DistributedDataParallel，做的是同一件事，只是把
                梯度攒成一桶一桶，边反向边通信

两个进程从同样的参数出发，拿到同样的平均梯度，做同样的更新，所以每一步
之后参数都一样，不用再同步参数。和一个进程比，只差在求和的顺序上，是
舍入误差。

运行（在CPU上，二三十秒）：
    cd code
    uv run python book/ch12/ddp_check.py
"""

import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from config import Config
from model import LLM

WORLD, B, T, STEPS = 2, 4, 128, 5


def batches():
    """每一步整批2B条随机序列。每个进程都生成同样的整批，各取自己那一半。"""
    gen = torch.Generator().manual_seed(1)
    for _ in range(STEPS):
        ids = torch.randint(0, 8192, (WORLD * B, T + 1), generator=gen)
        yield ids[:, :-1], ids[:, 1:]


def new_model():
    torch.manual_seed(0)
    return LLM(Config())


def make_opt(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)


def train_single():
    model = new_model()
    opt = make_opt(model)
    for x, y in batches():
        opt.zero_grad()
        model(x, y)[1].backward()
        opt.step()
    return model


def train_by_hand(rank):
    model = new_model()
    opt = make_opt(model)
    mine = slice(rank * B, (rank + 1) * B)
    for x, y in batches():
        opt.zero_grad()
        model(x[mine], y[mine])[1].backward()
        for p in model.parameters():           # 每个参数一次all-reduce
            dist.all_reduce(p.grad)             # 两个进程的梯度相加
            p.grad /= WORLD                     # 变成平均
        opt.step()
    return model


def train_ddp(rank):
    model = DDP(new_model())
    opt = make_opt(model)
    mine = slice(rank * B, (rank + 1) * B)
    for x, y in batches():
        opt.zero_grad()
        model(x[mine], y[mine])[1].backward()  # 反向时DDP已经做完all-reduce
        opt.step()
    return model.module


def max_rel_err(a, b):
    return max(((p - q).norm() / q.norm()).item()
               for p, q in zip(a.parameters(), b.parameters()))


def same(a, b):
    return all(torch.equal(p, q)
               for p, q in zip(a.parameters(), b.parameters()))


def flat(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def worker(rank):
    # 两个进程在同一台机器上，通过本机的回环网卡通信。
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29512"
    os.environ.setdefault("GLOO_SOCKET_IFNAME",
                          "lo0" if sys.platform == "darwin" else "lo")
    torch.set_num_threads(4)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)

    t = time.perf_counter()
    hand = train_by_hand(rank)
    t_hand = time.perf_counter() - t
    t = time.perf_counter()
    ddp = train_ddp(rank)
    t_ddp = time.perf_counter() - t

    # 两个进程的参数是不是一样：把对方的参数收过来比一比。
    mine = flat(hand)
    gathered = [torch.empty_like(mine) for _ in range(WORLD)]
    dist.all_gather(gathered, mine)
    if rank == 0:
        n = sum(p.numel() for p in hand.parameters())
        print(f"{WORLD}个进程，每个进程每步{B}条序列，训了{STEPS}步")
        print(f"手写：两个进程的参数逐位相同：{torch.equal(*gathered)}，"
              f"{t_hand:.1f}秒")
        print(f"DDP： 和手写的逐位相同：{same(ddp, hand)}，{t_ddp:.1f}秒")
        single = train_single()
        print(f"一个进程、每步{WORLD * B}条：和手写的最大相对误差 "
              f"{max_rel_err(hand, single):.1e}")
        print(f"每步每个进程发出的梯度：{n:,}个fp32，"
              f"{4 * n / 2**20:.0f} MiB")
    dist.destroy_process_group()


def main():
    mp.spawn(worker, nprocs=WORLD)


if __name__ == "__main__":
    main()
