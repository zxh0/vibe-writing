# /// script
# requires-python = ">=3.9"
# dependencies = ["matplotlib>=3.8"]
# ///
"""第五章 · 画ImageNet竞赛（ILSVRC）历年冠军的top-5错误率

画图要用matplotlib，它不在项目依赖里，所以脚本开头用PEP 723单独声明。
运行时不要写`python`，让uv按那几行注释现装一个环境：
    cd code
    uv run ch05/plot_imagenet.py

图写到本书的`images/ch05/imagenet.png`。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "STHeiti", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parents[2] / "images" / "ch05" / "imagenet.png"

# 各年冠军的top-5错误率（%），2012年起都是深度卷积网络
WINNERS = [
    ("2010", "NEC-UIUC", 28.2),
    ("2011", "XRCE", 25.8),
    ("2012", "AlexNet", 15.3),
    ("2013", "ZFNet", 11.7),
    ("2014", "GoogLeNet", 6.7),
    ("2015", "ResNet", 3.57),
]
HUMAN = 5.1  # 人类水平的估计值

fig, ax = plt.subplots(figsize=(6, 3.2), dpi=200)
labels = [f"{y}\n{name}" for y, name, _ in WINNERS]
values = [v for _, _, v in WINNERS]
colors = ["#bbbbbb", "#bbbbbb"] + ["#3366cc"] * 4
bars = ax.bar(labels, values, color=colors, width=0.6)
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:g}%",
            ha="center", va="bottom", fontsize=8)
ax.axhline(HUMAN, color="#cc3333", linestyle="--", linewidth=1)
ax.text(5.45, HUMAN, f"人类\n{HUMAN}%", color="#cc3333",
        ha="left", va="center", fontsize=8)
ax.set_xlim(-0.5, 6.1)
ax.set_ylabel("top-5 错误率（%）", fontsize=9)
ax.set_ylim(0, 32)
ax.tick_params(labelsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print(f"写到 {OUT}")
