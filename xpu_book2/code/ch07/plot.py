# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""画本章的两张图：双缓冲的时间线，TPU v1的roofline。"""
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS"]
OUT = Path(__file__).parents[2] / "images" / "ch07"
OUT.mkdir(parents=True, exist_ok=True)
D, S, M, N = 1350, 256, 1350, 4
COLORS = ("#8cb4d9", "#fde68a", "#a7d99b", "#f4a6a6")


def serial():
    t = 0
    for _ in range(N):
        yield t, t + D, t + D + S
        t += D + S + M


def overlapped():
    dram, start = 0, None
    for _ in range(N):
        dram += D
        load = dram if start is None else max(dram, start)
        start = load + S if start is None else max(load + S, start + M)
        yield dram - D, load, start


fig, axes = plt.subplots(2, 1, figsize=(9, 3.8), sharex=True)
for ax, plan, title in ((axes[0], serial, "一步一步来"),
                        (axes[1], overlapped, "双缓冲加FIFO")):
    for i, (read, load, start) in enumerate(plan()):
        for y, (t, w) in enumerate(((read, D), (load, S), (start, M))):
            ax.barh(y, w, left=t, color=COLORS[i], ec="#475569", lw=0.8)
            if w > 500:
                ax.text(t + w / 2, y, f"第{i + 1}块", ha="center", va="center", fontsize=9)
    ax.set_yticks(range(3), ["读DRAM", "装进阵列", "计算"])
    ax.invert_yaxis()
    ax.set_title(title, fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
axes[1].set_xlabel("时钟周期")
fig.tight_layout()
fig.savefig(OUT / "timeline.png", dpi=200, bbox_inches="tight")

# 论文表1的运算次数/权重字节，表3的TOPS
APPS = {"MLP0": (200, 12.3), "MLP1": (168, 9.7), "LSTM0": (64, 3.7),
        "LSTM1": (96, 2.8), "CNN0": (2888, 86.0), "CNN1": (1750, 14.1)}
SHIFT = {"MLP0": (6, 4), "MLP1": (6, -13), "LSTM0": (-44, 0),
         "LSTM1": (6, -10), "CNN0": (8, -12), "CNN1": (8, -3)}


def roof(x):
    return min(91.8, 34e9 * x * 2 / 1e12)


fig, ax = plt.subplots(figsize=(8, 4))
xs = [10 * 1.05 ** i for i in range(143)]
ax.plot(xs, [roof(x) for x in xs], color="#4e79a7", lw=2)
ax.axvline(1350, color="#9ca3af", ls="--", lw=1)
ax.text(1300, 1.2, "拐点：1350", ha="right", color="#6b7280")
for name, (x, y) in APPS.items():
    c = {"M": "#e15759", "L": "#f2a35c", "C": "#59a14f"}[name[0]]
    ax.plot(x, y, "o", color=c)
    ax.annotate(name, (x, y), xytext=SHIFT[name], textcoords="offset points", color=c)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(1, 150)
ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1000", "10000"])
ax.set_yticks([1, 10, 100], ["1", "10", "100"])
ax.set_xlabel("每读1个字节的权重，做多少次乘加")
ax.set_ylabel("性能（TOPS）")
ax.grid(alpha=0.3)
fig.savefig(OUT / "roofline.png", dpi=200, bbox_inches="tight")
