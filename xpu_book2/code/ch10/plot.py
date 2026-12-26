# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""画本章的图：我们的估算与论文实测，以及各部件的忙闲。"""
from pathlib import Path

import matplotlib.pyplot as plt

from apps import APPS, PAPER, simulate

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]
OUT = Path(__file__).parents[2] / "images" / "ch10"
OUT.mkdir(parents=True, exist_ok=True)
names = list(APPS)
reports = [simulate(s) for s in APPS.values()]


def bars(ax, groups, fmt):
    """每个应用一组柱子，groups是[(图例, 数值, 颜色)]。"""
    w = 0.8 / len(groups)
    for i, (label, values, color) in enumerate(groups):
        xs = [x + (i - (len(groups) - 1) / 2) * w for x in range(len(names))]
        b = ax.bar(xs, values, w * 0.92, color=color, label=label)
        ax.bar_label(b, fmt=fmt, fontsize=8, padding=2)
    ax.set_xticks(range(len(names)), names)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=9, loc="upper left")


fig, axes = plt.subplots(2, 1, figsize=(8, 5.4))
bars(axes[0], [("我们的估算", [r.tops for r in reports], "#4e79a7"),
               ("论文的实测", [PAPER[n][2] for n in names], "#f2a35c")], "%.1f")
axes[0].set_title("性能（TOPS）", fontsize=11, loc="left")
axes[0].set_ylim(0, 105)
bars(axes[1], [("DRAM", [100 * r.dram for r in reports], "#8cb4d9"),
               ("阵列", [100 * r.active for r in reports], "#e8c33c"),
               ("激活单元", [100 * r.act for r in reports], "#7fbf6f")], "%.0f%%")
axes[1].set_title("各部件忙碌的时间占比", fontsize=11, loc="left")
axes[1].set_ylim(0, 160)
axes[1].legend(frameon=False, fontsize=9, loc="upper left", ncols=3)
fig.tight_layout()
fig.savefig(OUT / "compare.png", dpi=200, bbox_inches="tight")
