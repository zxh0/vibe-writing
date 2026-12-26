# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""画本章的图：每次乘加的能量、需要的权重带宽，随batch的变化。"""
from pathlib import Path

import matplotlib.pyplot as plt

from dataflow import CLOCK, FLOWS, energy

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]
OUT = Path(__file__).parents[2] / "images" / "ch05"
OUT.mkdir(parents=True, exist_ok=True)

S, K, N = 144, 2048, 4096
COLORS = dict(zip(FLOWS, ("#4e79a7", "#e15759", "#59a14f")))
fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.2))

batches = [2 ** i for i in range(13)]
for f in FLOWS:
    left.plot(batches, [energy(b, K, N, S, f) / (b * K * N) for b in batches],
              "o-", ms=3, color=COLORS[f], label=f"{f}不动")
left.set_yscale("log")
left.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
left.minorticks_off()
left.set_title("每次乘加的能量（pJ，不计DRAM）", fontsize=11)

full = [S * 2 ** (i / 4) for i in range(20)]
right.plot(full, [S * CLOCK / 1e9] * len(full), color=COLORS["和"],
           label="和不动、输入不动")
right.plot(full, [S * S / b * CLOCK / 1e9 for b in full],
           color=COLORS["权重"], label="权重不动")
right.set_ylim(0, 115)
right.set_title("满速计算需要的权重带宽（GB/s）", fontsize=11)

for ax in (left, right):
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
left.set_xticks([1, 16, 144, 1024, 4096], ["1", "16", "144", "1024", "4096"])
right.set_xticks([144, 512, 1024, 4096], ["144", "512", "1024", "4096"])
fig.savefig(OUT / "batch.png", dpi=200, bbox_inches="tight")
