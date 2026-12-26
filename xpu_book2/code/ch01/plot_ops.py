# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""画出矩阵乘法在运算次数和数据读写里各占多少。"""
from pathlib import Path

import matplotlib.pyplot as plt

from count_ops import count_all

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]
OUT = Path(__file__).parents[2] / "images" / "ch01" / "ops-share.png"

models = count_all()
fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
for ax, key, title in zip(axes, ("ops", "data"), ("运算次数", "读写的数据")):
    for i, (name, c) in enumerate(models):
        d = getattr(c, key)
        share = 100 * d["matmul"] / sum(d.values())
        ax.barh(i, share, color="#4e79a7", label="矩阵乘法" if i == 0 else None)
        ax.barh(i, 100 - share, left=share, color="#f2c58c",
                label="其他" if i == 0 else None)
        ax.text(share / 2, i, f"{share:.1f}%", ha="center", va="center",
                color="white", fontsize=11)
    ax.set_title(title)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(range(len(models)), [n for n, _ in models])
axes[0].invert_yaxis()
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200)
