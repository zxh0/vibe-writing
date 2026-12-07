# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""生成第三章的对照实验图：两种协议各跑几次，轮数与花费落在哪里。

用法（在本目录下）：
    uv run plots.py

图片写到 toyllm_book3/images/ch03/，正文里用 ../images/ch03/xxx.png 引用。
数据取自 code/book/ch03 那组对照（2026-12-04）：文本协议 7/4/4 轮，
原生工具调用 4/4/4/5 轮。改数字时图和正文的表一起改。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

OUT = Path(__file__).resolve().parents[3] / "images" / "ch03"

TEXT_C = "#F2C58C"    # 文本协议（<bash> 标签）
NATIVE_C = "#A7D3B0"  # 原生工具调用

TEXT = {"turns": [7, 4, 4], "cost": [0.0011, 0.0004, 0.0005]}
NATIVE = {"turns": [4, 4, 4, 5], "cost": [0.0005, 0.0005, 0.0004, 0.0008]}


def strip(ax, groups, key, fmt, ylim, yticks, ylabels, title):
    """一列一组点。同一个值跑了几次就合并成一个点，旁边标次数——
    点的稀疏与密集正是要看的：原生那几个点叠在一起，文本那个 7 轮孤零零的。"""
    for col, (name, data) in enumerate(groups):
        counts = {}
        for v in data[key]:
            counts[v] = counts.get(v, 0) + 1
        for v, n in counts.items():
            ax.scatter([col], [v], s=74, color=data["color"],
                       edgecolor="white", linewidth=1.4, zorder=3)
            label = fmt.format(v) + (f" ×{n}" if n > 1 else "")
            ax.text(col + 0.055, v, label, fontsize=8.5, color="#333333",
                    va="center", ha="left")

    ax.set_xticks([0, 1])
    ax.set_xticklabels([n for n, _ in groups], fontsize=10)
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_title(title, fontsize=11, color="#333333", pad=9)
    ax.tick_params(axis="both", labelsize=9, colors="#444444")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.set_axisbelow(True)


def compare():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.1))
    groups = [
        ("文本协议（<bash>标签）", {"turns": TEXT["turns"], "cost": TEXT["cost"], "color": TEXT_C}),
        ("原生工具调用", {"turns": NATIVE["turns"], "cost": NATIVE["cost"], "color": NATIVE_C}),
    ]
    strip(ax1, groups, "turns", "{:g}", (3.4, 7.7), [4, 5, 6, 7], ["4", "5", "6", "7"], "轮数")
    ax1.set_ylabel("轮", fontsize=9, color="#444444")

    strip(ax2, groups, "cost", "{:.4f}", (0.0002, 0.0013),
          [0.0004, 0.0006, 0.0008, 0.0010], ["0.0004", "0.0006", "0.0008", "0.0010"], "花费")
    ax2.set_ylabel("美元", fontsize=9, color="#444444")

    fig.tight_layout()
    fig.savefig(OUT / "compare.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    compare()
    print(f"写到 {OUT}")
