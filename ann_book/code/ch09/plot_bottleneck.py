# /// script
# requires-python = ">=3.9"
# dependencies = ["matplotlib>=3.8"]
# ///
"""第九章 · 画编解码结构在两个任务上、按输入长度分组的准确率

数字来自 `uv run python ch09/seq2seq.py --task date|copy` 的输出。
画图要用matplotlib，它不在项目依赖里，所以脚本开头用PEP 723单独声明。
运行时不要写`python`，让uv按那几行注释现装一个环境：
    cd code
    uv run ch09/plot_bottleneck.py

图写到本书的`images/ch09/bottleneck.png`。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "STHeiti", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parents[2] / "images" / "ch09" / "bottleneck.png"

GROUPS = ["0～9", "10～19", "20～29", "30以上"]
DATE = [99.42, 100.00, 100.00, 100.00]
COPY = [95.35, 65.11, 5.93, 0.00]

fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
xs = range(len(GROUPS))
w = 0.36
b1 = ax.bar([x - w / 2 for x in xs], DATE, w, label="日期翻译", color="#1f77b4")
b2 = ax.bar([x + w / 2 for x in xs], COPY, w, label="抄写数字", color="#d62728")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                f"{b.get_height():.0f}%", ha="center", fontsize=9)
ax.set_xticks(list(xs), GROUPS)
ax.set_xlabel("输入长度（字符数）")
ax.set_ylabel("准确率（%）")
ax.set_ylim(0, 122)
ax.legend(loc="upper center", ncol=2, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print(OUT)
