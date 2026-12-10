# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""生成第十二章的四张数据图。

grow.png    一个长任务，每轮重发多少、累计多少
policy.png  四种整理策略：峰值、累计输入、花费
plan.png    笔记挂在哪，命中率和花费的差别
hits.png    六个探针：命中多少、未命中多少

用法（在本目录下）：
    uv run plots.py

数据来自 data/ 下同一次运行留下的四个文件；图片写到 toyllm_book3/images/ch12/。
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
DATA = HERE / "data"
OUT = HERE.parents[2] / "images" / "ch12"

GREY = "#B8B8B8"
BLUE = "#9DB4CE"
ORANGE = "#E8B48C"
GREEN = "#A8C4A2"
DARK = "#555555"

POLICY_LABELS = {"none": "不整理", "crop": "裁剪", "compact": "压缩",
                 "compact+note": "压缩＋笔记"}


def thin(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#E8E8E8", lw=0.6)
    ax.set_axisbelow(True)


def grow():
    rec = json.loads((DATA / "grow.json").read_text())
    rounds = [r["round"] for r in rec["per_round"]]
    prompt = [r["prompt"] for r in rec["per_round"]]
    total, cumulative = 0, []
    for v in prompt:
        total += v
        cumulative.append(total)

    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    bars = ax.bar(rounds, prompt, color=BLUE, width=0.7)
    ax.set_xlabel("第几轮", fontsize=8.5)
    ax.set_ylabel("输入词元", fontsize=8.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(labelsize=8)
    ax.set_ylim(0, max(prompt) * 1.28)
    thin(ax)

    ax2 = ax.twinx()
    line, = ax2.plot(rounds, cumulative, color=ORANGE, lw=2)
    ax2.set_ylabel("累计输入词元", fontsize=8.5, color="#8a5a2b")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax2.tick_params(labelsize=8, colors="#8a5a2b")
    for s in ("top", "left"):
        ax2.spines[s].set_visible(False)

    ax.legend([bars, line], ["这一轮发出去的", "累计花掉的"], fontsize=8,
              frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "grow.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def policy():
    rows = json.loads((DATA / "results.json").read_text())
    groups = ["none", "crop", "compact", "compact+note"]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.2))
    specs = [("peak_prompt", "峰值上下文（词元）"),
             ("total_in", "累计输入（词元）"),
             ("cost_cent", "花费（美分）")]
    for ax, (key, title) in zip(axes, specs):
        vals = []
        for g in groups:
            rs = [r for r in rows if r["policy"] == g]
            if key == "total_in":
                vals.append([r["usage"]["hit"] + r["usage"]["miss"] for r in rs])
            elif key == "cost_cent":
                vals.append([r["cost"] * 100 for r in rs])
            else:
                vals.append([r[key] for r in rs])
        for i, vs in enumerate(vals):
            ax.scatter([i] * len(vs), vs, s=18, color=DARK, zorder=3, alpha=0.8)
            mean = statistics.mean(vs)
            ax.hlines(mean, i - 0.24, i + 0.24, color=ORANGE, lw=2, zorder=4)
            ax.text(i + 0.28, mean, f"{mean:,.2f}" if key == "cost_cent" else f"{mean:,.0f}",
                    va="center", fontsize=7.5, color="#333333")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([POLICY_LABELS[g] for g in groups], fontsize=8, rotation=20,
                           ha="right")
        ax.set_title(title, fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        low = min(min(v) for v in vals)
        high = max(max(v) for v in vals)
        ax.set_ylim(low * 0.86, high * 1.12)
        if key != "cost_cent":
            ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        thin(ax)
    fig.tight_layout()
    fig.savefig(OUT / "policy.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plan():
    rows = json.loads((DATA / "plan.json").read_text())
    order = [("compact+note", "笔记不进历史"), ("compact+append", "笔记追加进历史")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.2))
    for ax, key, title in ((axes[0], "rate", "缓存命中比例（%）"),
                           (axes[1], "cost", "一次运行的花费（美分）")):
        xs, labels = [], []
        for i, (policy, label) in enumerate(order):
            rs = [r for r in rows if r["policy"] == policy]
            for j, r in enumerate(rs):
                hit, miss = r["usage"]["hit"], r["usage"]["miss"]
                v = hit / max(hit + miss, 1) * 100 if key == "rate" else r["cost"] * 100
                ax.bar(i + (j - 0.5) * 0.34, v, width=0.3,
                       color=ORANGE if policy == "compact+note" else BLUE)
                ax.text(i + (j - 0.5) * 0.34, v + (1.2 if key == "rate" else 0.015),
                        f"{v:.0f}" if key == "rate" else f"{v:.2f}",
                        ha="center", fontsize=7.5, color="#333333")
            xs.append(i)
            labels.append(label)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title, fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        if key == "rate":
            ax.set_ylim(0, 100)
        else:
            ax.set_ylim(0, max(r["cost"] for r in rows) * 100 * 1.2)
        thin(ax)
    fig.tight_layout()
    fig.savefig(OUT / "plan.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cache():
    rows = json.loads((DATA / "cache.json").read_text())
    labels = [r["label"] for r in rows]
    hits = [r["hit"] for r in rows]
    misses = [r["miss"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
    ys = list(range(len(rows)))[::-1]
    ax.barh(ys, hits, color=BLUE, height=0.6, label="命中")
    ax.barh(ys, misses, left=hits, color=ORANGE, height=0.6, label="未命中")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("一次请求的输入词元", fontsize=8.5)
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(axis="x", labelsize=8)
    for y, h, m in zip(ys, hits, misses):
        ax.text(h + m, y, f" 命中 {h / max(h + m, 1):.0%}", va="center", fontsize=8,
                color="#333333")
    ax.set_xlim(0, max(h + m for h, m in zip(hits, misses)) * 1.25)
    ax.legend(fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), ncol=2)
    thin(ax)
    fig.tight_layout()
    fig.savefig(OUT / "hits.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    grow()
    policy()
    plan()
    cache()
    print("写到", OUT)
