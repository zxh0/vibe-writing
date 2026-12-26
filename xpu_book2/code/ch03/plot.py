# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""画本章的两张图：乘加单元的面积对比，对称与非对称量化的映射。"""
from pathlib import Path

import matplotlib.pyplot as plt

from area import ADD, MACS, MUL, mac

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]
OUT = Path(__file__).parents[2] / "images" / "ch03"
OUT.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(8, 3))
for i, (m, a) in enumerate(MACS):
    mul, add, total = MUL[m][0], ADD[a][0], mac(m, a)[0]
    ax.barh(i, mul, color="#4e79a7", label="乘法器" if i == 0 else None)
    ax.barh(i, add, left=mul, color="#f2a35c", label="加法器" if i == 0 else None)
    ax.text(total + 120, i, f"{total:,}", va="center")
ax.set_yticks(range(len(MACS)), [f"{m}乘法，{a}累加" for m, a in MACS])
ax.invert_yaxis()
ax.set_xlim(0, 13200)
ax.set_xlabel("面积（平方微米，45纳米工艺）")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper right")
fig.savefig(OUT / "area.png", dpi=200, bbox_inches="tight")

fig, axes = plt.subplots(1, 2, figsize=(9, 2.7))
CASES = [("对称量化：零点固定为0", 3.0 / 127, 0),
         ("非对称量化：零点为-128", 3.0 / 255, -128)]
for ax, (title, s, z) in zip(axes, CASES):
    def pos(q):
        return q / 128 * 3
    ax.set_title(title, fontsize=12)
    for y, name in ((1, "实数"), (0, "整数")):
        ax.plot([-3.2, 3.2], [y, y], color="#475569", lw=1)
        ax.text(-3.5, y, name, ha="right", va="center")
    ax.plot([0, 3], [1, 1], color="#4e79a7", lw=6, solid_capstyle="butt")
    ax.plot([pos(z), pos(127)], [0, 0], color="#4e79a7", lw=6, solid_capstyle="butt")
    if z == 0:
        ax.plot([pos(-128), 0], [0, 0], color="#e5e7eb", lw=6, solid_capstyle="butt")
        ax.text(pos(-64), 0.13, "用不到", ha="center", color="#6b7280")
    for r in (0, 1.5, 3.0):
        q = round(r / s) + z
        ax.annotate("", (pos(q), 0.06), (r, 0.94),
                    arrowprops=dict(arrowstyle="->", color="#e15759"))
        ax.text(r, 1.12, f"{r:g}", ha="center")
        ax.text(pos(q), -0.28, f"{q}", ha="center")
    if z == 0:
        ax.text(pos(-128), -0.28, "-128", ha="center", color="#6b7280")
    ax.set_xlim(-4.3, 3.5)
    ax.set_ylim(-0.4, 1.3)
    ax.axis("off")
fig.savefig(OUT / "quant.png", dpi=200, bbox_inches="tight")
