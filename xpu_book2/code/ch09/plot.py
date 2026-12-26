# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""画本章的两张图：手写数字程序的时间线，TPU v1的面积分配。"""
from pathlib import Path

import matplotlib.pyplot as plt

from control import generate, timeline
from demo import DRAM, HALF, PCIE, S, SHAPES

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]
OUT = Path(__file__).parents[2] / "images" / "ch09"
OUT.mkdir(parents=True, exist_ok=True)
UNITS = {"READ_HOST": 0, "WRITE_HOST": 0, "READ_WEIGHTS": 1,
         "MATMUL": 2, "ACTIVATE": 3}
COLORS = ("#8cb4d9", "#f2a35c")             # 第一层，第二层

program = generate(SHAPES, S, HALF)
times = timeline(program, S, DRAM, HALF, host=PCIE)
fig, ax = plt.subplots(figsize=(9, 2.8))
for p, (a, b) in zip(program, times):
    if p.op not in UNITS:
        continue
    second = (p.tile == 4 or p.ub == 256 and p.op == "MATMUL"
              or p.cfg == 1 or p.op == "WRITE_HOST")
    y = UNITS[p.op]
    ax.barh(y, b - a, left=a, height=0.6, color=COLORS[second],
            ec="#475569", lw=0.8)
    if p.op == "READ_WEIGHTS":
        ax.text((a + b) / 2, y, f"第{p.tile}块", ha="center", va="center",
                fontsize=9)
ax.set_yticks(range(4), ["主机接口", "读权重", "矩阵乘", "激活"])
ax.invert_yaxis()
ax.set_xlabel("时钟周期（蓝色是第一层，橙色是第二层）")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT / "timeline.png", dpi=200, bbox_inches="tight")

AREA = {"存储": 37, "计算": 30, "接口": 10, "控制": 2, "其他": 21}
fig, ax = plt.subplots(figsize=(7, 2.4))
bars = ax.barh(list(AREA), list(AREA.values()), height=0.6,
               color=["#8cb4d9", "#fde68a", "#a7d99b", "#e15759", "#d1d5db"])
ax.bar_label(bars, fmt="%d%%", padding=4)
ax.invert_yaxis()
ax.set_xlim(0, 42)
ax.set_xticks([])
ax.spines[["top", "right", "bottom"]].set_visible(False)
fig.savefig(OUT / "area.png", dpi=200, bbox_inches="tight")
