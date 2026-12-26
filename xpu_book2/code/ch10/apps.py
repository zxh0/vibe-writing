# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""仿照论文的应用做几个负载，在我们的芯片上估算，和论文的实测对比。"""
import sys
from dataclasses import dataclass
from math import ceil
from pathlib import Path

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / f"ch0{n}") for n in (2, 5, 8)]
from chip import schedule, split, timeline
from dataflow import energy
from workloads import macs

S, HALF, CLOCK = 256, 2048, 700e6
DDR3, DRAM_PJ = 34e9, 250.0

# 层数、权重总数、batch来自论文表1；每个矩阵的形状是我们凑出来的，
# 使权重总数和“有效权重占一整块的比例”接近论文（CNN0的权重多了18%）
APPS = {
    "MLP0": [(200, 2048, 2048)] * 5,
    "MLP1": [(168, 1280, 960)] * 4,
    "LSTM0": [(64, 1024, 2048)] * 24,
    "LSTM1": [(96, 600, 600)] * 94,
    "CNN0": [(8 * 19 * 19, 9 * 256, 256)] * 16,
}
# 论文表3：阵列工作、等权重加装权重的时间占比，以及实测TOPS
PAPER = {"MLP0": (12.7, 53.9 + 15.9, 12.3), "MLP1": (10.6, 44.2 + 13.4, 9.7),
         "LSTM0": (8.2, 58.1 + 15.8, 3.7), "LSTM1": (10.5, 62.1 + 17.1, 2.8),
         "CNN0": (78.2, 0.0, 86.0)}


@dataclass
class Report:
    seconds: float
    active: float               # 阵列有输入流过的时间占比
    wait: float                 # 等权重的时间占比
    dram: float                 # DRAM忙碌的时间占比
    act: float                  # 激活单元忙碌的时间占比
    tops: float
    watts: float                # 按每次运算的能量估算的功耗


def simulate(shapes, bandwidth=DDR3, clock=CLOCK):
    cost = ceil(S * S / (bandwidth / clock))
    tiles = schedule(shapes, S, HALF, [cost] * len(shapes))
    total, wait, _, _ = timeline(tiles, S)
    joules = sum(energy(rows, K, N, S, "权重") for M, K, N in shapes
                 for _, rows in split(M, HALF)) * 1e-12
    joules += len(tiles) * S * S * DRAM_PJ * 1e-12
    t = total / clock
    return Report(t, sum(x.rows for x in tiles) / total, wait / total,
                  len(tiles) * cost / total,
                  sum(x.rows for x in tiles if x.last) / total,
                  2 * macs(shapes) / t / 1e12, joules / t)


if __name__ == "__main__":
    print("          权重   一次batch     阵列工作       等权重"
          "          TOPS")
    print("         (百万)     (毫秒)   我们   论文   我们   论文"
          "   我们   论文   比值")
    for name, shapes in APPS.items():
        r, (active, wait, tops) = simulate(shapes), PAPER[name]
        w = sum(k * n for _, k, n in shapes) / 1e6
        print(f"{name:<6}{w:>9.1f}{r.seconds * 1e3:>11.2f}"
              f"{r.active:>8.1%}{active:>6.1f}%{r.wait:>7.1%}{wait:>6.1f}%"
              f"{r.tops:>7.1f}{tops:>7.1f}{r.tops / tops:>7.2f}")

    print("\n各部件忙碌的时间占比，以及估算的功耗")
    print("          DRAM     阵列     激活     功耗(W)   TOPS/W")
    for name, shapes in APPS.items():
        r = simulate(shapes)
        print(f"{name:<6}{r.dram:>8.1%}{r.active:>9.1%}{r.act:>9.1%}"
              f"{r.watts:>10.1f}{r.tops / r.watts:>9.2f}")

    print("\nMLP0，改变batch")
    print("batch   计算时间(毫秒)   每秒推理次数   达到峰值")
    for batch in (1, 16, 64, 200, 512, 1350, 2048):
        r = simulate([(batch, k, n) for _, k, n in APPS["MLP0"]])
        peak = 2 * S * S * CLOCK / 1e12
        print(f"{batch:>5}{r.seconds * 1e3:>14.2f}"
              f"{batch / r.seconds:>17,.0f}{r.tops / peak:>11.1%}")
