# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""模拟器的估算层：用公式算周期数，先和精确层比对，再用到大阵列上。"""
import sys
from math import ceil
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parents[1] / "ch02"))
from systolic import matmul
from workloads import macs, workloads

MAC, SRAM = 0.3, 100.0 / 8      # 一次乘加、片上存储读写1字节的能量（pJ）


def cycles(M, K, N, S):
    """T个数据块首尾相接，加上一次填充和一次排空。"""
    T = ceil(M / S) * ceil(N / S)
    return (T - 1) * max(K, S) + K + 2 * (S - 1) + S


def energy(M, K, N, S):
    """乘加，加上读输入、读权重、写32位结果，单位pJ。"""
    reads = M * K * ceil(N / S) + K * N * ceil(M / S)
    return M * K * N * MAC + (reads + 4 * M * N) * SRAM


def score(shapes, S):
    """依次做完一串矩阵乘法，返回(周期数, 利用率, 能量pJ)。"""
    c = sum(cycles(*s, S) for s in shapes)
    return c, macs(shapes) / (S * S * c), sum(energy(*s, S) for s in shapes)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    same, n = 0, 200
    for _ in range(n):
        S = int(rng.integers(2, 9))
        M, K, N = (int(v) for v in rng.integers(1, 25, 3))
        X = rng.integers(-128, 128, (M, K))
        W = rng.integers(-128, 128, (K, N))
        Y, t = matmul(X, W, S)
        same += (Y == X @ W).all() and t == cycles(M, K, N, S)
    print(f"{n}组随机尺寸，结果正确且周期数与公式相同的: {same}\n")

    S = 144
    print(f"{S}×{S}的阵列，算{S}×K乘K×{S}")
    for K in (1, 16, 144, 256, 1024, 4096):
        c = cycles(S, K, S, S)
        print(f"K = {K:>5,}  {c:>6,}拍  利用率 {K / c:>6.1%}")

    print(f"\n成绩单：第4章，{S}×{S}，和留在格子里，不计DRAM")
    print("负载            batch        周期数   利用率   每次乘加(pJ)")
    for batch in (1, 64):
        for name, shapes in workloads(batch).items():
            if batch > 1 and name.startswith("square"):
                continue
            c, u, e = score(shapes, S)
            b = "-" if name.startswith("square") else batch
            print(f"{name:<14}{b:>7}{c:>14,}{u:>9.1%}"
                  f"{e / macs(shapes):>13.2f}")
