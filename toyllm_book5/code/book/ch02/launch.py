"""一个kernel的启动要花多少钱。

    python book/ch02/launch.py --json /path/to/launch.json

三个实验。一、一层一层地拆开一次很小的运算的开销：一次空的Python函数调用；
PyTorch在CPU上做一次一个数的加法；在GPU上做同样的加法（CPU这边发出去要多久）；
用CUDA Graph把1000次加法录下来一次重放，看GPU上每个kernel本身要多久。
二、逐元素加法的耗时随数据量怎样变化：从1个数到6400多万个数。
三、一步decode：CPU把1238个kernel发出去要多久，GPU全部算完又要多久。
"""

import argparse
import json
import time

import torch

from gpu import default_device, med, pad, sync, time_events, us
from model import Model

LOOP = 10_000


def per_call(fn, dev):
    """连续调用LOOP次，最后同步一次，返回平均每次的秒数。重复5轮取中位数。"""
    ts = []
    for _ in range(5):
        sync(dev)
        t0 = time.perf_counter()
        for _ in range(LOOP):
            fn()
        sync(dev)
        ts.append((time.perf_counter() - t0) / LOOP)
    return med(ts)


def ladder(dev):
    print("一、一次很小的运算，每次要多久（连做1万次取平均）")

    def nothing():
        pass
    rows = [("空的Python函数调用", per_call(nothing, "cpu"))]
    x = torch.zeros(1)
    rows.append(("CPU上 x.add_(1)，x只有1个数",
                 per_call(lambda: x.add_(1), "cpu")))
    if dev == "cuda":
        y = torch.zeros(1, device="cuda")
        rows.append(("GPU上 y.add_(1)，CPU这边",
                     per_call(lambda: y.add_(1), "cuda")))
        rows.append(("GPU上每个kernel本身（CUDA Graph）", graph_add(y)))
    for name, t in rows:
        print(f"  {pad(name, 36)}{us(t):>10}")
    return {name: t for name, t in rows}


def graph_add(y, n=1000):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            y.add_(1)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            y.add_(1)
    return med(time_events(g.replay, "cuda", reps=20)) / n


def sweep(dev):
    print("\n二、y = x + 1，fp32，耗时随数据量的变化（每个量20次取中位数）")
    print("  元素个数        读写字节       耗时       等效带宽")
    rows = []
    for p in range(0, 27, 2):
        n = 1 << p
        x = torch.randn(n, device=dev)
        t = med(time_events(lambda: x + 1, dev, reps=20))
        nbytes = 2 * 4 * n                       # 读一遍x，写一遍y
        rows.append({"n": n, "bytes": nbytes, "seconds": t})
        print(f"  {n:>12,}{nbytes:>14,}{us(t):>11}"
              f"{nbytes / t / 1e9:>10.1f}GB/s")
    return rows


def decode(dev):
    model = Model(device=dev, dtype=torch.float32)
    cache = model.new_cache()
    g = torch.Generator().manual_seed(0)
    model.forward(torch.randint(0, 49152, (128,), generator=g).to(dev), cache)
    one = torch.tensor([42], device=dev)
    for _ in range(5):
        model.forward(one, cache)
    issue, total = [], []
    for _ in range(20):
        sync(dev)
        t0 = time.perf_counter()
        model.forward(one, cache)
        t1 = time.perf_counter()
        sync(dev)
        t2 = time.perf_counter()
        issue.append(t1 - t0)
        total.append(t2 - t0)
    print("\n三、一步decode，fp32（20次取中位数）")
    print(f"  CPU把所有kernel发出去     {us(med(issue))}")
    print(f"  到GPU全部算完             {us(med(total))}")
    return {"issue": med(issue), "total": med(total)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--json", default=None, help="把结果存成json，画图用")
    args = ap.parse_args()
    out = {"device": args.device, "ladder": ladder(args.device),
           "sweep": sweep(args.device), "decode": decode(args.device)}
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"\n存到了 {args.json}")


if __name__ == "__main__":
    main()
