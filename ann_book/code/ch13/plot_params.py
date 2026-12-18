# /// script
# requires-python = ">=3.9"
# dependencies = ["matplotlib>=3.8"]
# ///
"""第十三章 · 画从本书的迷你GPT到DeepSeek-V3的参数数量（对数坐标）

画图要用matplotlib，它不在项目依赖里，所以脚本开头用PEP 723单独声明。
运行时不要写`python`，让uv按那几行注释现装一个环境：
    cd code
    uv run ch13/plot_params.py

图写到本书的`images/ch13/params.png`。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "STHeiti", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parents[2] / "images" / "ch13" / "params.png"

# (名字, 参数数量, 标注)
MODELS = [
    ("迷你GPT\n（第十二章）", 822_849, "82万"),
    ("GPT-1\n2018", 117e6, "1.17亿"),
    ("BERT\n2018", 340e6, "3.4亿"),
    ("GPT-2\n2019", 1.5e9, "15亿"),
    ("GPT-3\n2020", 175e9, "1750亿"),
    ("DeepSeek-V3\n2024", 671e9, "6710亿"),
]

fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
xs = range(len(MODELS))
bars = ax.bar(xs, [m[1] for m in MODELS], color="#1f77b4", width=0.6)
ax.bar([len(MODELS) - 1], [37e9], color="#d62728", width=0.6,
       label="DeepSeek-V3每个词元实际用到的参数（370亿）")
for b, m in zip(bars, MODELS):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.4, m[2],
            ha="center", fontsize=9)
ax.set_yscale("log")
ax.set_ylim(1e5, 1e13)
ax.set_xticks(list(xs), [m[0] for m in MODELS], fontsize=9)
ax.set_ylabel("参数数量（对数坐标）")
ax.legend(loc="upper left", frameon=False, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print(OUT)
