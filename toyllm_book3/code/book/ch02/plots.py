# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""生成第二章的三张数据图：词元构成、价格对比、用量与花费的占比。

用法（在本目录下）：
    uv run plots.py

图片写到 toyllm_book3/images/ch02/，正文里用 ../images/ch02/xxx.png 引用。
数据取自 2026-12-03 那次运行（四轮，输入 1575、输出 347），改数字时三张图一起改。
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

OUT = Path(__file__).resolve().parents[3] / "images" / "ch02"

CACHED = "#A7D3B0"   # 输入，命中缓存
MISS = "#F2C58C"     # 输入，未命中缓存
OUTPUT = "#9BB7DA"   # 输出
PEAK = "#E58C8C"     # 高峰时段

CACHED_N, MISS_N, OUT_N = 768, 807, 347
COST_HIT, COST_MISS, COST_OUT = 2.304e-6, 1.2105e-4, 2.082e-4


def token_breakdown():
    """一根水平条：输入（命中 + 未命中）和输出各占多少。"""
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    total = CACHED_N + MISS_N + OUT_N

    ax.barh(0, CACHED_N, height=0.42, color=CACHED, edgecolor="white", linewidth=1.2)
    ax.barh(0, MISS_N, left=CACHED_N, height=0.42, color=MISS, edgecolor="white", linewidth=1.2)
    ax.barh(0, OUT_N, left=CACHED_N + MISS_N, height=0.42, color=OUTPUT, edgecolor="white", linewidth=1.2)

    for x, n, name in [(CACHED_N / 2, CACHED_N, "命中缓存"),
                       (CACHED_N + MISS_N / 2, MISS_N, "未命中"),
                       (CACHED_N + MISS_N + OUT_N / 2, OUT_N, "输出")]:
        ax.text(x, 0, f"{name}\n{n}", ha="center", va="center", fontsize=10, color="#333333")

    # 输入、输出各自的括号
    def bracket(x0, x1, y, text):
        ax.plot([x0, x0, x1, x1], [y + 0.07, y, y, y + 0.07],
                color="#888888", linewidth=1.0, solid_capstyle="butt")
        ax.text((x0 + x1) / 2, y - 0.16, text, ha="center", va="top", fontsize=10, color="#444444")

    bracket(0, CACHED_N + MISS_N, -0.34, f"输入 {CACHED_N + MISS_N}（82%）")
    bracket(CACHED_N + MISS_N, total, -0.34, f"输出 {OUT_N}（18%）")

    ax.set_xlim(0, total)
    ax.set_ylim(-0.8, 0.5)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "token_breakdown.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def prices():
    """六根柱子：三项价格 × 平常/高峰。纵轴取对数，否则最便宜的两根看不见。"""
    labels = ["输入，命中缓存", "输入，未命中缓存", "输出"]
    normal = [0.003, 0.15, 0.60]
    peak = [0.006, 0.30, 1.20]
    x = range(len(labels))
    w = 0.34

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    b1 = ax.bar([i - w / 2 for i in x], normal, w, label="平常时段", color=CACHED)
    b2 = ax.bar([i + w / 2 for i in x], peak, w, label="高峰时段", color=PEAK)

    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.12,
                    f"{b.get_height():g}", ha="center", va="bottom", fontsize=9, color="#333333")

    ax.set_yscale("log")
    ax.set_ylim(0.002, 2.2)
    ax.set_yticks([0.003, 0.01, 0.03, 0.1, 0.3, 1])
    ax.set_yticklabels(["0.003", "0.01", "0.03", "0.1", "0.3", "1"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("美元 / 百万词元", fontsize=10, color="#444444")
    ax.tick_params(axis="both", labelsize=9, colors="#444444")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUT / "prices.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def split():
    """两个饼图：词元数各占多少，钱各占多少。"""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))
    sets = [
        (axes[0], [CACHED_N, MISS_N, OUT_N], "词元数"),
        (axes[1], [COST_HIT, COST_MISS, COST_OUT], "花费"),
    ]
    names = ["命中缓存", "未命中", "输出"]
    colors = [CACHED, MISS, OUTPUT]

    for ax, values, title in sets:
        total = sum(values)
        wedges, _ = ax.pie(values, colors=colors, startangle=90, counterclock=False,
                           wedgeprops=dict(edgecolor="white", linewidth=1.5))
        # 标题放到底部，顶部留给最窄的那块标签
        ax.text(0, -1.52, title, ha="center", va="center", fontsize=11, color="#333333")
        for w, v, name in zip(wedges, values, names):
            ang = math.radians((w.theta1 + w.theta2) / 2)
            cos, sin = math.cos(ang), math.sin(ang)
            ax.annotate(f"{name}\n{v / total * 100:.1f}%",
                        xy=(cos * 0.92, sin * 0.92), xytext=(cos * 1.32, sin * 1.32),
                        ha="center", va="center", fontsize=9, color="#333333",
                        arrowprops=dict(arrowstyle="-", color="#999999", linewidth=0.8,
                                        shrinkA=0, shrinkB=2))
        ax.set_xlim(-1.55, 1.55)
        ax.set_ylim(-1.75, 1.45)

    fig.tight_layout()
    fig.savefig(OUT / "split.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    token_breakdown()
    prices()
    split()
    print(f"写到 {OUT}")
