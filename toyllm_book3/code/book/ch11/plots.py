# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""生成第十一章的两张数据图。

cost.png：同一份系统提示词，加上不同长度的项目记忆，每轮的词元数。
runs.png：四组各三次运行，一共十二次的输入词元，横线是每组的均值。

用法（在本目录下）：
    uv run plots.py

数据来自 data/counts.json（count.py 量的）和 data/results.json（bench.py
跑的），都是 2026-12-10 这一次；图片写到 toyllm_book3/images/ch11/。
"""

import json
import statistics
from pathlib import Path

import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt

matplotlib.use("Agg")

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "images" / "ch11"
COUNTS = json.loads((HERE / "data" / "counts.json").read_text())
RUNS = json.loads((HERE / "data" / "results.json").read_text())

GREY = "#B8B8B8"
BLUE = "#9DB4CE"
ORANGE = "#E8B48C"
DARK = "#555555"
LABELS = {"none": "无记忆", "doc": "短记忆", "long": "长记忆", "stale": "过期的记忆"}


def cost():
    rows = [(r["name"], r["tokens"]) for r in COUNTS]
    fig, ax = plt.subplots(figsize=(6.3, 2.25))
    ys = range(len(rows))
    vals = [v for _, v in rows]
    colors = [GREY if n == "无记忆" else BLUE for n, _ in rows]
    colors[-1] = ORANGE
    ax.barh(list(ys), vals, color=colors, height=0.62)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([n for n, _ in rows], fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(150, 12000)
    ax.set_xlabel("一轮请求的输入词元（对数刻度）", fontsize=8.5)
    for y, v in zip(ys, vals):
        ax.text(v * 1.1, y, f"{v:,}", va="center", fontsize=8.5, color="#333333")
    ax.tick_params(axis="x", labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#E5E5E5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "cost.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def runs():
    groups = ["none", "doc", "long", "stale"]
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    for i, g in enumerate(groups):
        vals = [r["tokens"]["prompt"] for r in RUNS if r["group"] == g]
        ax.scatter([i] * len(vals), vals, s=22, color=DARK, zorder=3, alpha=0.75)
        mean = statistics.mean(vals)
        ax.hlines(mean, i - 0.28, i + 0.28, color=ORANGE, lw=2, zorder=4)
        ax.text(i + 0.32, mean, f"{mean:,.0f}", va="center", fontsize=8, color="#333333")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([LABELS[g] for g in groups], fontsize=8.5)
    ax.set_ylim(9000, 22000)
    ax.set_ylabel("一次运行的输入词元", fontsize=8.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(axis="y", labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#E5E5E5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "runs.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cost()
    runs()
    print("写到", OUT)
