# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""用估算层决定累加器的深度，并更新成绩单。"""
import sys
from math import ceil
from pathlib import Path

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / f"ch0{n}") for n in (2, 5, 6, 7)]
from chip import schedule, split, timeline
from dataflow import CLOCK, energy
from memory import attention
from size import benches
from workloads import macs

S, DRAM = 256, ceil(256 * 256 / (34e9 / CLOCK))
DRAM_PJ = 250.0


def score(shapes, half=2048, halves=2):
    """返回(时间线, 从DRAM读的权重字节数)。"""
    drams = [0 if attention(s) else DRAM for s in shapes]
    tiles = schedule(shapes, S, half, drams)
    return (timeline(tiles, S, halves=halves),
            sum(S * S for t in tiles if t.dram))


if __name__ == "__main__":
    loads = dict(benches())
    names = ("square-1024", "CNN/64", "Transformer/64")
    print("每一列的累加器个数，对周期数的影响")
    print(f"{'':<22}" + "".join(f"{n:>16}" for n in names))
    for depth in (512, 1024, 2048, 4096, 8192):
        for halves, kind in ((1, "不分"), (2, "双缓冲")):
            row = [score(loads[n], depth // halves, halves)[0][0]
                   for n in names]
            pad = " " * (8 - 2 * len(kind))
            print(f"{depth:>6}个，{kind}{pad}" + " " * 4
                  + "".join(f"{v:>16,}" for v in row))

    print("\n每次乘加，从DRAM读权重的能量(pJ)")
    print(f"{'每半的深度':<17}" + "".join(f"{n:>16}" for n in names))
    for half in (512, 1024, 2048, 4096, 10**9):
        row = [score(loads[n], half)[1] * DRAM_PJ / macs(loads[n])
               for n in names]
        label = f"{half:,}" if half < 10**9 else "不限"
        pad = 22 - len(label) - (2 if half == 10**9 else 0)
        print(label + " " * pad + "".join(f"{v:>16.2f}" for v in row))

    print(f"\n把累加值送回主机处理，需要的带宽: {S * 4 * CLOCK / 1e9:.0f} GB/s")

    print("\n成绩单：第8章，256×256，累加器2×2048")
    print(f"{'':<15}     周期数  等权重  等累加器  等上一层  达到峰值"
          "  每次乘加pJ")
    for name, shapes in loads.items():
        (t, weights, room, layer), read = score(shapes)
        n = macs(shapes)
        e = sum(energy(rows, K, N, S, "权重") for M, K, N in shapes
                for _, rows in split(M, 2048)) / n + read * DRAM_PJ / n
        print(f"{name:<15}{t:>11,}{weights / t:>8.1%}{room / t:>10.1%}"
              f"{layer / t:>10.1%}{n / (S * S * t):>10.1%}{e:>12.2f}")
