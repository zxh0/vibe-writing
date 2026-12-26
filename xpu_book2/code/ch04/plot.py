# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""画本章的两张图：每拍有多少格子在工作，利用率随K的变化。"""
from pathlib import Path

import matplotlib.pyplot as plt

from estimate import cycles

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]
OUT = Path(__file__).parents[2] / "images" / "ch04"
OUT.mkdir(parents=True, exist_ok=True)

S = 16
fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
for ax, K in zip(axes, (16, 128)):
    total = cycles(S, K, S, S)
    busy = [sum(0 <= t - i - j < K for i in range(S) for j in range(S))
            for t in range(total)]
    ax.fill_between(range(total), busy, step="post", color="#8cb4d9")
    ax.axvspan(total - S, total, color="#fde68a", alpha=0.6, lw=0)
    ax.text(total - S / 2, 128, "排空", ha="center", va="center")
    ax.axhline(S * S, color="#e15759", ls="--", lw=1)
    ax.set_title(f"K = {K}，共{total}拍，利用率{K / total:.0%}", fontsize=11)
    ax.set_xlim(0, total)
    ax.set_ylim(0, 275)
    ax.set_xlabel("时钟周期")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("在做乘加的格子数")
fig.savefig(OUT / "active.png", dpi=200, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(8, 3.6))
ks = [2 ** (i / 4) for i in range(0, 53)]
for S, c in ((32, "#59a14f"), (64, "#4e79a7"), (144, "#e15759"), (256, "#f2a35c")):
    ax.plot(ks, [100 * k / (k + 3 * S - 2) for k in ks], color=c, label=f"{S}×{S}")
ax.set_xscale("log", base=2)
ax.set_xticks([1, 16, 256, 1024, 4096], ["1", "16", "256", "1024", "4096"])
ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
ax.set_xlabel("中间维度K（对数刻度）")
ax.set_ylabel("利用率")
ax.grid(alpha=0.3)
ax.legend(title="阵列尺寸", frameon=False)
fig.savefig(OUT / "util.png", dpi=200, bbox_inches="tight")
