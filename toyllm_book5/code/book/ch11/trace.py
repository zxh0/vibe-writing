"""用torch.profiler把一步decode按算子拆开：PyTorch原来的写法和本章的写法。

    python book/ch11/trace.py --dtype float16

和第1章的trace_decode.py一样，给model.py清单上的每个函数套一个标签，在
已有128个词元的缓存后面decode STEPS步。每个算子列出：每步调用几次，CPU
这边平均每次多少微秒，GPU上每步一共多少毫秒，每步启动几个kernel。
CPU那一列回答第4章留下的问题：自己写的kernel，从Python调用一次是不是
比PyTorch的同一个算子贵。注意profiler会让CPU这边慢上好几倍，CPU的时间
只能两种写法互相比。
"""

import argparse
import functools

import torch
from torch.profiler import ProfilerActivity, profile, record_function

import model as M
from gpu import pad

STEPS = 10
CONTEXT = 128


def label(fn, name):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with record_function(name):
            return fn(*args, **kwargs)
    return wrapped


def gpu_us(evt):
    for name in ("device_time_total", "cuda_time_total"):
        if hasattr(evt, name):
            return getattr(evt, name)
    return 0.0


def n_kernels(evt):
    return len(getattr(evt, "kernels", [])) + sum(
        n_kernels(c) for c in evt.cpu_children)


# profiler只把PyTorch自己的算子启动的kernel记在标签名下，我们用C++直接
# 启动的不算，所以按kernel的名字归类。lm_head和linear用的是同一个kernel，
# 分不开，都算在linear里。
BY_NAME = {"add_rms_norm_kernel": "add_rms_norm",
           "rms_norm_block_kernel": "rms_norm", "gemv_": "linear",
           "rope_kernel": "rope", "attn_": "attention",
           "silu_mul_cat_kernel": "silu_mul_cat"}


def measure(model, one, cache):
    for _ in range(3):
        cache.length = CONTEXT
        model.forward(one, cache)
    torch.cuda.synchronize()
    acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with profile(activities=acts) as prof:
        for _ in range(STEPS):
            cache.length = CONTEXT
            model.forward(one, cache)
        torch.cuda.synchronize()
    CPU, CUDA = torch.autograd.DeviceType.CPU, torch.autograd.DeviceType.CUDA
    rows = {name: [0, 0.0, 0.0, 0] for name in M.OPS}
    for e in prof.events():
        if e.device_type == CPU and e.name in rows:
            r = rows[e.name]
            r[0] += 1
            r[1] += e.cpu_time_total
            r[2] += gpu_us(e)
            r[3] += n_kernels(e)
        elif e.device_type == CUDA:
            op = next((v for k, v in BY_NAME.items() if k in e.name), None)
            if op:
                rows[op][2] += e.time_range.elapsed_us()
                rows[op][3] += 1
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    model = M.Model(device="cuda", dtype=getattr(torch, args.dtype))
    for name in M.OPS:
        setattr(M, name, label(getattr(M, name), name))
    cache = model.new_cache()
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, model.cfg.vocab, (CONTEXT,), generator=g)
    model.forward(prompt.cuda(), cache)
    one = torch.tensor([42], device="cuda")

    res = {}
    for name, use in (("PyTorch原来的", False), ("本章", True)):
        M.USE_KERNELS, M.FUSE = use, use       # PyTorch原来的不合并
        res[name] = measure(model, one, cache)
    print(f"cuda，{args.dtype}，缓存里已有{CONTEXT}个词元，decode {STEPS}步"
          "取平均；每格是PyTorch原来的 / 本章")
    print(pad("算子", 14) + "每步调用      CPU每次(us)    GPU每步(ms)"
          "      每步kernel")
    total = {k: [0.0, 0] for k in res}
    for op in M.OPS:
        a, b = res["PyTorch原来的"][op], res["本章"][op]
        if a[0] == 0 and b[0] == 0:
            continue
        cells = []
        for r in (a, b):
            calls = r[0] // STEPS
            cpu = r[1] / r[0] if r[0] else 0.0
            cells.append((calls, cpu, r[2] / STEPS / 1000, r[3] // STEPS))
        for k, r in zip(res, (a, b)):
            total[k][0] += r[2] / STEPS / 1000
            total[k][1] += r[3] // STEPS
        (c1, u1, g1, k1), (c2, u2, g2, k2) = cells
        print(f"{pad(op, 14)}{c1:>4} /{c2:>4}{u1:>8.1f} /{u2:>6.1f}"
              f"{g1:>9.3f} /{g2:>6.3f}{k1:>9} /{k2:>5}")
    (g1, k1), (g2, k2) = total.values()
    print(f"{pad('合计', 14)}{'':>10}{'':>16}{g1:>9.3f} /{g2:>6.3f}"
          f"{k1:>9} /{k2:>5}")


if __name__ == "__main__":
    main()
