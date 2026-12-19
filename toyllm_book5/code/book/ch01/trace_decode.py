"""用torch.profiler看一次decode：每个算子花了多少时间，启动了哪些kernel。

    python book/ch01/trace_decode.py --device cuda --dtype float16
    uv run python book/ch01/trace_decode.py           # 本地CPU上也能跑

先给model.py里清单上的每个函数套一个标签（record_function），再在
一段已经有128个词元的缓存后面，连着decode STEPS步。输出三张表：
每个算子的时间，最费时的kernel，以及每步一共启动了多少个kernel。
还会存一份chrome trace，用chrome://tracing或Perfetto打开就能看时间线。
"""

import argparse
import functools
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

import model as M

STEPS = 10      # 量几步decode
CONTEXT = 128   # decode之前缓存里已有多少个词元


def label(fn, name):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with record_function(name):
            return fn(*args, **kwargs)
    return wrapped


def gpu_us(evt):
    """一个CPU事件及其子事件启动的kernel一共跑了多久。
    不同版本的torch字段名不一样：cuda_time_total后来改叫device_time_total。"""
    for name in ("device_time_total", "cuda_time_total"):
        if hasattr(evt, name):
            return getattr(evt, name)
    return 0.0


def n_kernels(evt):
    """一个CPU事件及其子事件一共启动了多少个kernel。"""
    return len(getattr(evt, "kernels", [])) + sum(
        n_kernels(c) for c in evt.cpu_children)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default=None, help="chrome trace存到哪里")
    args = ap.parse_args()
    cuda = args.device.startswith("cuda")

    model = M.Model(device=args.device, dtype=getattr(torch, args.dtype))
    for name in M.OPS:
        setattr(M, name, label(getattr(M, name), name))

    cache = model.new_cache()
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, model.cfg.vocab, (CONTEXT,), generator=g)
    model.forward(prompt.to(args.device), cache)
    one = torch.tensor([42], device=args.device)
    for _ in range(3):                                   # 预热
        model.forward(one, cache)
    if cuda:
        torch.cuda.synchronize()

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    with profile(activities=acts) as prof:
        for _ in range(STEPS):
            with record_function("decode_step"):
                model.forward(one, cache)
                if cuda:
                    torch.cuda.synchronize()

    CPU, CUDA = torch.autograd.DeviceType.CPU, torch.autograd.DeviceType.CUDA
    events = prof.events()
    steps = [e for e in events if e.device_type == CPU
             and e.name == "decode_step"]
    step_ms = sum(e.cpu_time_total for e in steps) / STEPS / 1000
    print(f"{args.device}，{args.dtype}，缓存里已有{CONTEXT}个词元，"
          f"decode {STEPS}步取平均")
    print(f"每步的墙上时间（含最后的同步） {step_ms:.2f}ms\n")

    # 表一：每个算子。只数最外层的标签（嵌套的不会出现，这里没有嵌套）
    rows = {name: [0, 0.0, 0.0, 0] for name in M.OPS}
    for e in events:
        if e.device_type == CPU and e.name in rows:
            r = rows[e.name]
            r[0] += 1
            r[1] += e.cpu_time_total
            r[2] += gpu_us(e)
            r[3] += n_kernels(e)
    head = "算子          每步调用  CPU(ms)"
    print(head + ("  GPU(ms)  每步kernel" if cuda else ""))
    for name, (count, cpu_t, gpu_t, nk) in rows.items():
        line = (f"{name:<14}{count // STEPS:>6}"
                f"{cpu_t / STEPS / 1000:>9.2f}")
        if cuda:
            line += f"{gpu_t / STEPS / 1000:>9.2f}{nk // STEPS:>11}"
        print(line)
    if not cuda:
        return

    # 表二：kernel。GPU上的事件里，标签自己的那一份（user annotation）不算
    labels = set(M.OPS) | {"decode_step"}
    kernels = {}
    for e in events:
        if e.device_type == CUDA and e.name not in labels:
            k = kernels.setdefault(e.name, [0, 0.0])
            k[0] += 1
            k[1] += e.time_range.elapsed_us()
    busy_ms = sum(t for _, t in kernels.values()) / STEPS / 1000
    n = sum(c for c, _ in kernels.values()) / STEPS
    print(f"\nGPU真正在算的时间：每步{busy_ms:.2f}ms，"
          f"占墙上时间的{busy_ms / step_ms:.0%}")
    print(f"每步启动kernel {n:.0f}个，{len(kernels)}种。最费时的15种：")
    print("每步次数  每步时间(us)  kernel")
    top = sorted(kernels.items(), key=lambda kv: kv[1][1], reverse=True)
    for name, (count, t) in top[:15]:
        name = name if len(name) <= 54 else name[:51] + "..."
        print(f"{count / STEPS:>8.0f}{t / STEPS:>14.1f}  {name}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(args.out)
        print(f"\nchrome trace 存到了 {args.out}")


if __name__ == "__main__":
    main()
