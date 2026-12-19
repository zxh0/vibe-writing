"""怎样量准一步decode的时间。

    python book/ch02/timing.py

同一步decode，用四种办法量：不同步直接看CPU的钟（错的）；前后同步再看
CPU的钟；用CUDA事件在GPU上计时；以及第一次跑（冷启动）和预热之后的差别。
最后连跑200步，看时间的分布：最小、中位数、平均、90分位、最大。
"""

import argparse
import statistics
import time

import torch

from gpu import default_device, med, sync, time_events, time_host, us
from model import Model

CONTEXT = 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    dev = args.device

    model = Model(device=dev, dtype=getattr(torch, args.dtype))
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, model.cfg.vocab, (CONTEXT,), generator=g).to(dev)
    one = torch.tensor([42], device=dev)
    print(f"{dev}，{args.dtype}，缓存里已有{CONTEXT}个词元")

    # 冷启动：进程里第一次前向，要初始化cuBLAS、加载kernel
    cache = model.new_cache()
    sync(dev)
    t0 = time.perf_counter()
    model.forward(prompt, cache)
    sync(dev)
    cold_prefill = time.perf_counter() - t0
    t0 = time.perf_counter()
    model.forward(one, cache)
    sync(dev)
    cold_decode = time.perf_counter() - t0
    warm = med(time_host(lambda: model.forward(one, cache), dev, reps=20))
    print("\n冷启动")
    print(f"  第一次prefill          {us(cold_prefill)}")
    print(f"  第一次decode           {us(cold_decode)}")
    print(f"  预热之后的decode       {us(warm)}")

    # 四种量法
    def no_sync():
        t0 = time.perf_counter()
        model.forward(one, cache)
        return time.perf_counter() - t0
    wrong = med([no_sync() for _ in range(20)])
    sync(dev)
    host = med(time_host(lambda: model.forward(one, cache), dev))
    event = med(time_events(lambda: model.forward(one, cache), dev))
    print("\n同一步decode，三种量法（各20次取中位数）")
    print(f"  不同步，看CPU的钟      {us(wrong)}")
    print(f"  前后同步，看CPU的钟    {us(host)}")
    print(f"  CUDA事件               {us(event)}")

    # 分布
    cache = model.new_cache()
    model.forward(prompt, cache)
    ts = time_host(lambda: model.forward(one, cache), dev, reps=200)
    ts.sort()
    print(f"\n连续decode 200步（缓存从{CONTEXT + 3}涨到{CONTEXT + 203}）")
    print(f"  最小 {us(ts[0])}  中位数 {us(med(ts))}  "
          f"平均 {us(statistics.mean(ts))}  90分位 {us(ts[179])}  "
          f"最大 {us(ts[-1])}")


if __name__ == "__main__":
    main()
