# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""生成第四章的数据图：工具定义占了提示词多少词元。

用法（在本目录下）：
    uv run plots.py

图片写到 toyllm_book3/images/ch04/。数据取自 2026-12-07 那次测量
（tool_cost.py，同一个模型，同一段系统提示和任务）。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

OUT = Path(__file__).resolve().parents[3] / "images" / "ch04"

BASE = 45
COUNTS = [0, 1, 2, 3, 4, 5, 6]
PROMPT = [45, 384, 487, 633, 723, 808, 929]

GREEN = "#A7D3B0"
GRAY = "#DDDDDD"


def cost():
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    colors = [GRAY] + [GREEN] * 6
    bars = ax.bar(COUNTS, PROMPT, 0.56, color=colors, edgecolor="white", linewidth=1.2)

    for b, v in zip(bars, PROMPT):
        ax.text(b.get_x() + b.get_width() / 2, v + 18, str(v),
                ha="center", va="bottom", fontsize=9, color="#333333")

    ax.axhline(BASE, color="#999999", linewidth=0.9, linestyle=(0, (4, 3)))

    ax.set_xticks(COUNTS)
    ax.set_xticklabels([str(c) for c in COUNTS], fontsize=10)
    ax.set_xlabel("工具个数", fontsize=10, color="#444444")
    ax.set_ylabel("提示词词元", fontsize=10, color="#444444")
    ax.set_ylim(0, 1080)
    ax.tick_params(axis="both", labelsize=9, colors="#444444")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#EEEEEE", linewidth=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUT / "cost.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cost()
    print(f"写到 {OUT}")
