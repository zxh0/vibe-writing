# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""同样65,536个乘加单元，做成一个大阵列，还是几个小阵列？"""
import sys
from collections import Counter
from math import ceil
from pathlib import Path

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / "ch02"), str(CODE / "ch04"), str(CODE / "ch05")]
from dataflow import CLOCK, cycles
from size import WS, benches, peak
from workloads import macs

CONFIGS = [(1, 256), (4, 128), (16, 64)]
DRAM = 34e9 / CLOCK             # TPU v1的内存带宽，每拍多少字节


def factors(P, n):
    """把P拆成n个因子相乘的所有办法。"""
    if n == 1:
        return [(P,)]
    return [(f,) + r for f in range(1, P + 1) if P % f == 0
            for r in factors(P // f, n - 1)]


def parallel(shape, copies, S, P):
    """P个阵列合作：沿M、K、N切开，或者分头做互相独立的几份，取最快的。"""
    M, K, N = shape

    def part(d, p):             # K和N按整块来分
        return min(d, ceil(ceil(d / S) / p) * S)
    return min(ceil(copies / c) * cycles(ceil(M / m), part(K, k), part(N, n),
                                         S, WS)
               for c, m, k, n in factors(P, 4))


def jobs(name, shapes):
    """注意力的各个头互相独立，可以同时做；其他矩阵乘法只能依次做。"""
    if not name.startswith("Transformer"):
        return [(s, 1, True) for s in shapes]
    heads = Counter(s for s in shapes if 64 in s)
    return ([(s, 1, True) for s in shapes if 64 not in s]
            + [(s, c, False) for s, c in heads.items()])


def run(name, shapes, S, P, bandwidth=None):
    """总周期数。给出带宽时，每次乘法不会快过把权重读进来的时间。"""
    t = 0
    for (M, K, N), copies, fixed in jobs(name, shapes):
        c = parallel((M, K, N), copies, S, P)
        if bandwidth and fixed:
            c = max(c, K * N / bandwidth)
        t += c
    return t


def table(bandwidth=None):
    print(f"{'':<16}" + "".join(f"{f'{P}×({S}×{S})':>14}" for P, S in CONFIGS))
    for name, shapes in benches():
        t = [run(name, shapes, S, P, bandwidth) for P, S in CONFIGS]
        print(f"{name:<16}" + "".join(
            f"{2 * macs(shapes) * CLOCK / c / 1e12:>14.2f}" for c in t))


if __name__ == "__main__":
    print("峰值都是 " + " / ".join(f"{peak(S, P):.1f}" for P, S in CONFIGS)
          + " TOPS")
    print("每拍要送进阵列的输入字节数: "
          + " / ".join(str(P * S) for P, S in CONFIGS))
    print("读这些输入的功耗: " + " / ".join(
        f"{P * S * CLOCK * 12.5e-12:.1f}" for P, S in CONFIGS) + " W")
    print("\n有效算力(TOPS)，权重随要随有")
    table()
    print("\n有效算力(TOPS)，权重来自34 GB/s的DRAM")
    table(DRAM)
