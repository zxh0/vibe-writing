# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""一个阵列做多大合适：扫描边长，看利用率、有效算力和能量。"""
import sys
from math import ceil
from pathlib import Path

import numpy as np

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / "ch02"), str(CODE / "ch04"), str(CODE / "ch05")]
import weight
from dataflow import CLOCK, cycles, energy
from workloads import macs, workloads

WS = "权重"             # 第5章选定的数据流
SIZES = (32, 64, 128, 256, 512)


def peak(S, arrays=1):
    """峰值算力，TOPS。"""
    return arrays * S * S * CLOCK * 2 / 1e12


def benches():
    """成绩单的十个负载：(名字, 矩阵乘法的列表)。"""
    for batch in (1, 64):
        for name, shapes in workloads(batch).items():
            if name.startswith("square"):
                if batch == 1:
                    yield name, shapes
            else:
                yield f"{name}/{batch}", shapes


def total(shapes, S):
    return sum(cycles(*s, S, WS) for s in shapes)


if __name__ == "__main__":
    rng = np.random.default_rng(2)
    print("抽查：16×16的精确层")
    for M, K, N in [(5, 40, 33), (64, 48, 16), (30, 100, 20)]:
        X = rng.integers(-128, 128, (M, K))
        W = rng.integers(-128, 128, (K, N))
        Y, t = weight.matmul(X, W, 16)
        same = (Y == X @ W).all() and t == cycles(M, K, N, 16, WS)
        print(f"{M}×{K} 乘 {K}×{N}  {t}拍  与公式一致: {same}")

    print("\n100×100的权重放进阵列，占用的格子和实际利用率")
    print("阵列       块数   格子占用   M=100   M=10000")
    for S in SIZES:
        n = ceil(100 / S)
        u = [M * 1e4 / (S * S * cycles(M, 100, 100, S, WS))
             for M in (100, 10000)]
        print(f"{S}×{S:<6}{n * n:>4}{1e4 / (n * S) ** 2:>11.1%}"
              f"{u[0]:>9.1%}{u[1]:>9.1%}")

    head = "".join(f"{f'{S}×{S}':>10}" for S in SIZES)
    print(f"\n利用率{'':<10}{head}")
    for name, shapes in benches():
        print(f"{name:<16}" + "".join(
            f"{macs(shapes) / (S * S * total(shapes, S)):>10.1%}"
            for S in SIZES))
    print(f"\n有效算力(TOPS){'':<2}{head}")
    print(f"{'peak':<16}" + "".join(f"{peak(S):>10.1f}" for S in SIZES))
    for name, shapes in benches():
        print(f"{name:<16}" + "".join(
            f"{2 * macs(shapes) * CLOCK / total(shapes, S) / 1e12:>10.2f}"
            for S in SIZES))
    print(f"\n每次乘加(pJ){'':<4}{head}")
    for name, shapes in benches():
        print(f"{name:<16}" + "".join(
            f"{sum(energy(*s, S, WS) for s in shapes) / macs(shapes):>10.2f}"
            for S in SIZES))

    S = 256
    print(f"\n成绩单：第6章，{S}×{S}，权重不动，不计DRAM")
    print(f"{'':<16}      周期数   利用率   每次乘加(pJ)")
    for name, shapes in benches():
        c, n = total(shapes, S), macs(shapes)
        e = sum(energy(*s, S, WS) for s in shapes) / n
        print(f"{name:<16}{c:>12,}{n / (S * S * c):>9.1%}{e:>13.2f}")
