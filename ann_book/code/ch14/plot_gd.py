# /// script
# requires-python = ">=3.9"
# dependencies = ["matplotlib>=3.8", "numpy"]
# ///
"""第十四章 · 画梯度下降：在损失曲线上一步一步往下走

只有一个参数w（b固定为4），数据和 toy_gd.py 一样是直线 y = 3x + 4 上的五个点。
画图要用matplotlib，它不在项目依赖里，所以脚本开头用PEP 723单独声明。
运行时不要写`python`，让uv按那几行注释现装一个环境：
    cd code
    uv run ch14/plot_gd.py

图写到本书的`images/ch14/gd.png`。
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "STHeiti", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parents[2] / "images" / "ch14" / "gd.png"

xs = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
ys = 3 * xs + 4


def loss(w):
    return ((w * xs + 4 - ys) ** 2).mean()


def grad(w):
    return (2 * (w * xs + 4 - ys) * xs).mean()


ws = [0.0]
for _ in range(5):
    ws.append(ws[-1] - 0.05 * grad(ws[-1]))

fig, ax = plt.subplots(figsize=(6.4, 4), dpi=200)
grid = np.linspace(-0.5, 6.5, 200)
ax.plot(grid, [loss(w) for w in grid], color="#1f77b4", lw=2)
ax.plot(ws, [loss(w) for w in ws], "o", color="#d62728", zorder=3)
for a, b in zip(ws, ws[1:]):
    ax.annotate("", xy=(b, loss(b)), xytext=(a, loss(a)),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2))
ax.text(ws[0] + 0.1, loss(ws[0]), "起点 w=0", fontsize=10, va="center")
ax.text(3, -6, "最低点 w=3", ha="center", fontsize=10)
ax.set_xlabel("参数 w")
ax.set_ylabel("损失")
ax.set_ylim(-10, 60)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print(OUT)
