# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""画本章的两张图：一次乘加的能量构成，batch变化时工作点在roofline上的移动。"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from energy import MACHINES
from roofline import BATCHES, CHIPS, attainable, intensity

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]
OUT = Path(__file__).parents[2] / "images" / "ch02"
OUT.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(8, 2.7))
colors = {"计算": "#59a14f", "指令": "#f2a35c", "片上存储": "#8cb4d9"}
for i, (name, f) in enumerate(MACHINES):
    e, left = f(), 0
    total = sum(e.values())
    for part, v in e.items():
        w = 100 * v / total
        ax.barh(i, w, left=left, color=colors[part], label=part if i == 0 else None)
        if w > 6:
            ax.text(left + w / 2, i, f"{w:.0f}%", ha="center", va="center")
        left += w
    ax.text(102, i, f"{total:.2f} pJ", va="center")
ax.set_yticks(range(3), [n for n, _ in MACHINES])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
ax.spines[["top", "right"]].set_visible(False)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
fig.savefig(OUT / "energy.png", dpi=200, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.logspace(-1, 3.4, 220)
for (name, (peak, bw, wb)), c, dy in zip(CHIPS.items(), ("#4e79a7", "#e15759"), (-14, 8)):
    ax.plot(x, [attainable(peak, bw, i) for i in x], color=c, label=name)
    for b in BATCHES:
        i = intensity(b, wb)
        t = attainable(peak, bw, i)
        ax.plot(i, t, "o", color=c)
        ax.annotate(f"batch={b}", (i, t), xytext=(6 if dy < 0 else -6, dy),
                    textcoords="offset points", fontsize=9, color=c,
                    ha="left" if dy < 0 else "right")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("算术强度（次运算/字节）")
ax.set_ylabel("性能上限（TOPS）")
ax.set_ylim(0.01, 6)
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
fig.savefig(OUT / "roofline.png", dpi=200, bbox_inches="tight")
