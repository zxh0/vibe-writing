# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""画本章的三张图：切块示意、利用率热力图、一个大阵列与几个小阵列。"""
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from size import CLOCK, SIZES, benches, total
from split import CONFIGS, DRAM, run
from workloads import macs

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]
OUT = Path(__file__).parents[2] / "images" / "ch06"
OUT.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
for ax, S in zip(axes, (256, 128, 64)):
    n = ceil(100 / S)
    ax.add_patch(Rectangle((0, 0), n * S, n * S, fc="#e5e7eb", ec="none"))
    ax.add_patch(Rectangle((0, 0), 100, 100, fc="#8cb4d9", ec="none"))
    for r in range(n):
        for c in range(n):
            ax.add_patch(Rectangle((c * S, r * S), S, S, fc="none", ec="#475569", lw=1.5))
    ax.text(50, 32, "100×100", ha="center", va="center", fontsize=9)
    ax.set_title(f"{S}×{S}，{n * n}块\n占用{1e4 / (n * S) ** 2:.0%}的格子", fontsize=11)
    ax.set_xlim(-4, 262)
    ax.set_ylim(262, -4)
    ax.set_aspect("equal")
    ax.axis("off")
fig.savefig(OUT / "tiles.png", dpi=200, bbox_inches="tight")

rows = list(benches())
util = [[100 * macs(s) / (S * S * total(s, S)) for S in SIZES] for _, s in rows]
fig, ax = plt.subplots(figsize=(7, 4))
ax.imshow(util, cmap="Blues", vmin=0, vmax=130, aspect="auto")
for i, line in enumerate(util):
    for j, u in enumerate(line):
        ax.text(j, i, f"{u:.1f}%", ha="center", va="center",
                color="white" if u > 85 else "#111827")
ax.set_xticks(range(len(SIZES)), [f"{S}×{S}" for S in SIZES])
ax.set_yticks(range(len(rows)), [n for n, _ in rows])
ax.xaxis.tick_top()
ax.tick_params(length=0)
ax.spines[:].set_visible(False)
fig.savefig(OUT / "heat.png", dpi=200, bbox_inches="tight")

names = ("CNN/64", "Transformer/64", "MLP/64", "LSTM/64")
picked = [(n, s) for n in names for m, s in rows if m == n]
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3), sharey=True)
for ax, bw, title in zip(axes, (None, DRAM), ("权重随要随有", "权重来自34 GB/s的DRAM")):
    for k, ((P, S), c) in enumerate(zip(CONFIGS, ("#4e79a7", "#f2a35c", "#59a14f"))):
        y = [2 * macs(s) * CLOCK / run(n, s, S, P, bw) / 1e12 for n, s in picked]
        bars = ax.bar([i + (k - 1) * 0.27 for i in range(len(picked))], y, 0.25,
                      color=c, label=f"{P}个{S}×{S}")
        ax.bar_label(bars, fmt="%.0f", fontsize=8)
    ax.set_xticks(range(len(picked)), [n.split("/")[0] for n in names])
    ax.set_title(title + "（batch为64）", fontsize=11)
    ax.set_ylim(0, 102)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("有效算力（TOPS）")
axes[1].legend(frameon=False)
fig.savefig(OUT / "split.png", dpi=200, bbox_inches="tight")
