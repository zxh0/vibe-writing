# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""估算层：比较三种数据流的周期数、访存量、带宽和能量。"""
import sys
from math import ceil
from pathlib import Path

import numpy as np

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / "ch02"), str(CODE / "ch04")]
import systolic
import weight
from workloads import macs, workloads

CLOCK = 700e6
MAC = 0.3               # 一次乘加的能量（pJ）
SRAM = 100.0 / 8        # 1MB片上存储，每字节（pJ），存输入和权重
ACC = 20.0 / 8          # 32KB的小存储，每字节（pJ），每列一块，累加部分和


def cycles(M, K, N, S, flow):
    """留在格子里的矩阵切成T块，沿剩下的那个维度L依次流过。"""
    a, b, L = {"权重": (K, N, M), "和": (M, N, K), "输入": (K, M, N)}[flow]
    T = ceil(a / S) * ceil(b / S)
    return S + (T - 1) * max(L, S) + L + 2 * (S - 1)


def traffic(M, K, N, S, flow):
    """各类数据进出片上存储的字节数：读输入，读权重，写结果，累加器读写。"""
    m, k, n = ceil(M / S), ceil(K / S), ceil(N / S)
    x = M * K * (1 if flow == "输入" else n)
    w = K * N * (1 if flow == "权重" else m)
    # 和不留在格子里时，每个K块都要把部分和读出来、加上、再写回去
    acc = 0 if flow == "和" else 4 * M * N * (2 * k - 1)
    return x, w, 4 * M * N, acc


def energy(M, K, N, S, flow):
    x, w, y, acc = traffic(M, K, N, S, flow)
    return M * K * N * MAC + (x + w + y) * SRAM + acc * ACC


def score(shapes, S, flow):
    c = sum(cycles(*s, S, flow) for s in shapes)
    e = sum(energy(*s, S, flow) for s in shapes)
    return c, macs(shapes) / (S * S * c), e / macs(shapes)


FLOWS = ("和", "权重", "输入")


def exact(X, W, S, flow):
    if flow == "和":
        return systolic.matmul(X, W, S)
    if flow == "权重":
        return weight.matmul(X, W, S)
    Y, t = weight.matmul(W.T, X.T, S)   # 输入不动，等于转置后的权重不动
    return Y.T, t


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    n = 200
    for flow in FLOWS:
        same = 0
        for _ in range(n):
            S = int(rng.integers(2, 9))
            M, K, N = (int(v) for v in rng.integers(1, 25, 3))
            X = rng.integers(-128, 128, (M, K))
            W = rng.integers(-128, 128, (K, N))
            Y, t = exact(X, W, S, flow)
            same += (Y == X @ W).all() and t == cycles(M, K, N, S, flow)
        print(f"{flow}不动: {n}组随机尺寸，结果和周期数都正确的 {same}")

    S = 144
    print(f"\n{S}×{S}，LSTM的矩阵（K=2048，N=4096），平均每次乘加的能量(pJ)")
    print("batch   和不动   权重不动   输入不动")
    for b in (1, 16, 64, 144, 256, 1024, 4096):
        e = [energy(b, 2048, 4096, S, f) / (b * 2048 * 4096) for f in FLOWS]
        print(f"{b:>5}{e[0]:>9.2f}{e[1]:>11.2f}{e[2]:>11.2f}")

    print(f"\n{S}×{S}，满速计算时，每秒要送进阵列多少权重(GB/s)")
    print("batch   和不动   权重不动")
    for b in (144, 256, 1024, 4096):
        print(f"{b:>5}{S * CLOCK / 1e9:>9.1f}"
              f"{S * S / b * CLOCK / 1e9:>11.1f}")
    print(f"带宽只有34 GB/s时，权重不动也要batch达到"
          f"{ceil(S * S * CLOCK / 34e9)}才能满速")

    print(f"\n成绩单：第5章，{S}×{S}，不计DRAM")
    print("                          利用率               每次乘加(pJ)")
    print("负载          batch   和不动 权重不动 输入不动"
          "   和不动 权重不动 输入不动")
    for batch in (1, 64):
        for name, shapes in workloads(batch).items():
            square = name.startswith("square")
            if batch > 1 and square:
                continue
            r = [score(shapes, S, f) for f in FLOWS]
            print(f"{name:<13}{'-' if square else batch:>6}"
                  f"{r[0][1]:>9.1%}{r[1][1]:>9.1%}{r[2][1]:>9.1%}"
                  f"{r[0][2]:>9.2f}{r[1][2]:>9.2f}{r[2][2]:>9.2f}")

    print("\n权重不动时的总周期数")
    for batch in (1, 64):
        for name, shapes in workloads(batch).items():
            if batch == 1 or not name.startswith("square"):
                print(f"{name:<13}{batch:>4}"
                      f"{score(shapes, S, '权重')[0]:>13,}")
