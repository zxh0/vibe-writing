"""tl.dot在T4上用没用Tensor Core，块取多大最快。

    python book/ch13/dot.py --json dot.json

一、编译fp16和fp32的矩阵乘法，在PTX里数Tensor Core的指令（mma）和
    CUDA核心的乘加（fma、mad）各有几条。
二、fp16，2048的方阵，块的大小BM x BN、每次几列BK、每个程序几个warp，
    逐个组合量一遍，单位TFLOPS；--json把结果存下来画图。编译或者运行不了的打“-”。
三、让triton.autotune自己挑，和cuBLAS、第9章的CUDA版比。
"""

import argparse
import json
import os
import re
import tempfile
import time
from pathlib import Path

CACHE = tempfile.mkdtemp()
os.environ["TRITON_CACHE_DIR"] = CACHE                 # 要在导入之前设

import torch
import torch.nn.functional as F

import kernels
from gpu import med, pad, rpad, time_events

try:
    import triton_matmul as tm
except ImportError:
    raise SystemExit("没有Triton")

DTYPES = (torch.float16, torch.float32)


def rand(n, k, dtype):
    return torch.randn(n, k, device="cuda", dtype=dtype) * 0.05


def tflops(fn, n):
    """n x n的方阵。一次几毫秒以上，用CUDA事件量就够准。"""
    try:
        t = med(time_events(fn, "cuda", reps=5, warmup=1))
    except Exception:                                  # 寄存器不够之类
        return None
    return 2 * n ** 3 / t / 1e12


def show(v):
    return f"{v:>8.2f}" if v is not None else f"{'-':>8}"


def instructions():
    print("一、PTX里的指令")
    for dtype in DTYPES:
        before = set(Path(CACHE).rglob("*.ptx"))
        a = rand(64, 64, dtype)
        tm.gemm(a, a)
        torch.cuda.synchronize()
        new = set(Path(CACHE).rglob("*.ptx")) - before
        if not new:
            print("缓存目录里没有新的.ptx")
        for f in new:
            text = f.read_text()
            mma = len(re.findall(r"\bw?mma\.|\bmma_|\bwmma\b", text))
            fma = len(re.findall(r"\b(?:fma|mad)\.\S*f(?:16|32)", text))
            smem = len(re.findall(r"\b(?:ld|st)\.shared", text))
            print(f"  {pad(str(dtype)[6:], 9)}Tensor Core {mma} 条，"
                  f"浮点乘加 {fma} 条，共享内存读写 {smem} 条")


def sweep():
    n, res, warps = 2048, [], (4, 8)
    a, w = rand(n, n, torch.float16), rand(n, n, torch.float16)
    print(f"\n二、fp16，{n}的方阵，TFLOPS")
    print(pad("BM x BN", 11) + "".join(
        rpad(f"BK{bk},{nw}w", 10) for bk in (16, 32, 64) for nw in warps))
    for bm, bn in ((16, 16), (32, 32), (32, 64), (64, 64), (128, 64)):
        row = []
        for bk in (16, 32, 64):
            for nw in warps:
                v = tflops(lambda: tm.gemm(a, w, bm, bn, bk, nw), n)
                row.append(v)
                res.append(dict(bm=bm, bn=bn, bk=bk, warps=nw, tflops=v))
        print(pad(f"{bm} x {bn}", 11) + "".join("  " + show(v) for v in row),
              flush=True)
    return res


def tuned():
    print("\n三、autotune挑的配置，TFLOPS")
    print(pad("", 16) + rpad("cuBLAS", 9) + rpad("CUDA版", 9)
          + rpad("Triton", 9) + "  挑一次用了")
    for dtype in DTYPES:
        for n in (1024, 2048):
            a, w = rand(n, n, dtype), rand(n, n, dtype)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            tm.gemm(a, w, tuned=True)
            torch.cuda.synchronize()
            cost = time.perf_counter() - t0
            row = [tflops(f, n) for f in (
                lambda: F.linear(a, w), lambda: kernels.gemm(a, w),
                lambda: tm.gemm(a, w, tuned=True))]
            print(pad(f"{str(dtype)[6:]} {n}", 16)
                  + "".join(" " + show(v) for v in row) + f"{cost:>10.1f}s")
    print("挑中的配置：")
    for key, cfg in getattr(tm.gemm_tuned_kernel, "cache", {}).items():
        print(f"  {cfg.kwargs}，num_warps={cfg.num_warps}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    instructions()
    res = sweep()
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
    tuned()


if __name__ == "__main__":
    main()
