"""第十二章 · 第六章的预训练，改成数据并行

用torchrun（即python -m torch.distributed.run）启动，几张卡就开几个
进程，每个进程跑这同一个脚本。和第六章的train.py比，改了这几处：

    1. 开头：从torchrun设的环境变量里读出自己是第几个进程（RANK）、
       一共几个（WORLD_SIZE），连上其他进程；有CUDA就用第LOCAL_RANK张卡
    2. 模型包一层DDP：反向时自动把梯度all-reduce成平均
    3. 取数据：所有进程用同一个随机数生成器，抽出整批的起点，每个进程
       只取自己那一份。一步用的数据，和一个进程、batch乘以进程数时一样
    4. 梯度累积：前几次前向放在no_sync()里，只在本地累加梯度，最后一次
       才通信，省掉多余的all-reduce
    5. 打印、验证、写日志、存模型，只有0号进程做。验证每批取
       batch×进程数条，和一个进程、batch加倍时用的验证数据一样

为了好读，第六章的断点续训、定期生成和对照实验的选项都去掉了。

运行（在Mac的CPU上，两个进程，几分钟）：
    cd code
    uv run python -m torch.distributed.run --nproc_per_node 2 \\
        book/ch12/train_ddp.py --name ddp2 --batch 4 --seq 128 --accum 2 \\
        --steps 60 --warmup 6 --eval-every 20 --eval-batches 4
    # 对照：一个进程，batch加倍，用的数据完全一样
    uv run python book/ch12/train_ddp.py --name ddp1 --batch 8 --seq 128 \\
        --accum 2 --steps 60 --warmup 6 --eval-every 20 --eval-batches 4
"""

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_

from adamw import param_groups
from config import CODE, DATA, Config
from export import save as export_model
from model import LLM
from schedule import lr_at


def setup():
    """返回(rank, world, device)。不是torchrun启动的，就是一个进程。"""
    if "RANK" not in os.environ:
        return 0, 1, "cuda" if torch.cuda.is_available() else "cpu"
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if torch.cuda.is_available():
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
        return rank, world, f"cuda:{local}"
    os.environ.setdefault("GLOO_SOCKET_IFNAME",
                          "lo0" if sys.platform == "darwin" else "lo")
    # CPU上几个进程分着用这台机器的核。
    torch.set_num_threads(max(1, os.cpu_count() // world))
    dist.init_process_group("gloo")
    return rank, world, "cpu"


def get_batch(data, B, T, gen, rank, world, device):
    """抽B×world个起点（每个进程抽的都一样），取第rank份的B段。"""
    starts = torch.randint(0, len(data) - T - 1, (B * world,), generator=gen)
    starts = starts[rank * B:(rank + 1) * B].tolist()
    chunk = np.stack([data[s:s + T + 1] for s in starts]).astype(np.int64)
    chunk = torch.from_numpy(chunk).to(device)
    return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def evaluate(model, data, B, T, n_batches, device, amp):
    """验证集开头的n_batches批，每次都是同样的数据，前后才好比。"""
    model.eval()
    total = 0.0
    for i in range(n_batches):
        start = i * B * (T + 1)
        chunk = data[start:start + B * (T + 1)].astype(np.int64)
        chunk = torch.from_numpy(chunk).view(B, T + 1).to(device)
        with amp:
            total += model(chunk[:, :-1], chunk[:, 1:])[1].item()
    model.train()
    return total / n_batches


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pretrain-ddp")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--runs", type=Path, default=CODE / "runs")
    ap.add_argument("--steps", type=int, default=3815)
    ap.add_argument("--batch", type=int, default=32,
                    help="每个进程每次前向的序列条数")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--export", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    rank, world, device = setup()
    main_proc = rank == 0
    out = args.runs / args.name
    train = np.memmap(args.data / "tokens" / "train.bin", dtype=np.uint16,
                      mode="r")
    val = np.memmap(args.data / "tokens" / "val.bin", dtype=np.uint16,
                    mode="r")

    # 每个进程用同样的种子建模型；DDP包装时还会把0号进程的参数广播一遍。
    torch.manual_seed(args.seed)
    raw = LLM(Config()).to(device)
    model = DDP(raw) if world > 1 else raw
    cuda = device.startswith("cuda")
    opt = torch.optim.AdamW(param_groups(raw, args.weight_decay), lr=args.lr,
                            betas=(0.9, 0.95), eps=1e-8, fused=cuda)
    scaler = torch.cuda.amp.GradScaler(enabled=cuda)
    amp = (torch.autocast("cuda", dtype=torch.float16) if cuda
           else nullcontext())
    gen = torch.Generator().manual_seed(args.seed)

    tokens_per_step = args.batch * args.seq * args.accum * world
    records = []
    if main_proc:
        out.mkdir(parents=True, exist_ok=True)
        print(f"{world}个进程，设备 {device}，每步 {args.batch}×{args.seq}"
              f"×{args.accum}×{world} = {tokens_per_step:,} 个词元")
        val_loss = evaluate(raw, val, args.batch * world, args.seq,
                            args.eval_batches, device, amp)
        records.append({"step": 0, "val_loss": val_loss})
        print(f"第{0:>5}步  验证loss {val_loss:.3f}")

    elapsed = 0.0
    for step in range(args.steps):
        t0 = time.perf_counter()
        lr = lr_at(step, args.lr, args.warmup, args.steps, args.lr / 10)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for micro in range(args.accum):
            x, y = get_batch(train, args.batch, args.seq, gen, rank, world,
                             device)
            last = micro == args.accum - 1
            # 不是最后一次：梯度只在本地累加，先不通信
            sync = nullcontext() if last or world == 1 else model.no_sync()
            with sync:
                with amp:
                    _, loss = model(x, y)
                scaler.scale(loss / args.accum).backward()
            loss_sum += loss.item()
        scaler.unscale_(opt)
        norm = clip_grad_norm_(raw.parameters(), args.clip).item()
        scaler.step(opt)
        scaler.update()
        elapsed += time.perf_counter() - t0

        # 每个进程的loss只是自己那份数据上的，平均一下才是整批的。
        loss = torch.tensor(loss_sum / args.accum, device=device)
        if world > 1:
            dist.all_reduce(loss)
            loss /= world
        done = step + 1
        if not main_proc:               # 0号进程验证时，其他进程在下一次
            continue                    # all-reduce那里等它
        rec = {"step": done, "loss": loss.item(), "lr": lr,
               "grad_norm": norm, "time": elapsed}
        if done % args.log_every == 0:
            print(f"第{done:>5}步  loss {rec['loss']:.3f}  梯度范数 "
                  f"{norm:5.2f}  每秒{done * tokens_per_step / elapsed:,.0f}"
                  f"个词元", flush=True)
        if done % args.eval_every == 0 or done == args.steps:
            rec["val_loss"] = evaluate(raw, val, args.batch * world,
                                       args.seq, args.eval_batches, device,
                                       amp)
            print(f"第{done:>5}步  验证loss {rec['val_loss']:.3f}")
        records.append(rec)

    if main_proc:
        (out / "log.jsonl").write_text("".join(
            json.dumps(r) + "\n" for r in records))
        print(f"纯训练{elapsed / 60:.1f}分钟")
        if args.export:
            export_model(raw, out / "model")
            print(f"模型目录存到 {out / 'model'}")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
