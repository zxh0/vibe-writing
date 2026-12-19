"""量速度：prefill一次喂CONTEXT个词元，decode一次喂一个，各花多久。

    python book/ch01/bench.py --device cuda
    uv run python book/ch01/bench.py                  # 本地CPU

GPU是异步的：Python这边一行执行完，GPU可能还没算完。所以每次计时前后
都要torch.cuda.synchronize()，先预热，再重复多次取中位数。
最后再量一下这块设备搬数据的速度（一次大的拷贝），给第三章估上限用。
"""

import argparse
import statistics
import time

import torch

from model import Model

CONTEXT = 128   # 提示词长度
DECODE = 64     # decode多少步


def timer(device):
    def now():
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter()
    return now


def bench(model, now):
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, model.cfg.vocab, (CONTEXT,), generator=g)
    prompt = prompt.to(model.device)
    one = torch.tensor([42], device=model.device)

    prefill = []
    for _ in range(5):
        cache = model.new_cache()
        t0 = now()
        model.forward(prompt, cache)
        prefill.append(now() - t0)

    decode = []
    for i in range(DECODE + 5):
        t0 = now()
        model.forward(one, cache)
        if i >= 5:                                        # 前5步当预热
            decode.append(now() - t0)
    return statistics.median(prefill[1:]), statistics.median(decode)


def bandwidth(device, now, mib=512):
    """一次拷贝mib MiB：读一遍再写一遍，所以搬了两倍的字节。"""
    x = torch.empty(mib * 2**20 // 4, device=device)
    y = torch.empty_like(x)
    y.copy_(x)
    ts = []
    for _ in range(10):
        t0 = now()
        y.copy_(x)
        ts.append(now() - t0)
    return 2 * x.numel() * 4 / statistics.median(ts) / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtypes", default=None,
                    help="逗号分隔；默认CPU只量float32，GPU量三种")
    args = ap.parse_args()
    now = timer(args.device)
    dtypes = args.dtypes or (
        "float32" if args.device == "cpu" else "float32,float16,bfloat16")

    print(f"SmolLM2-135M，prefill {CONTEXT}个词元，decode {DECODE}步取中位数")
    print("设备    精度       权重(MB)  prefill(ms)  decode每步(ms)  每秒词元")
    for name in dtypes.split(","):
        model = Model(device=args.device, dtype=getattr(torch, name))
        mb = sum(w.numel() * w.element_size()
                 for w in model.w.values()) / 1e6
        p, d = bench(model, now)
        print(f"{args.device:<8}{name:<10}{mb:>9.1f}{p * 1000:>13.2f}"
              f"{d * 1000:>16.2f}{1 / d:>10.1f}")
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    gbs = bandwidth(args.device, now)
    print(f"\n拷贝512MiB，实测搬数据的速度 {gbs:.0f}GB/s")


if __name__ == "__main__":
    main()
