# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""生成第十三章的两张数据图。

tradeoff.png  每种找法问一题要多少输入词元，命中缓存的和没命中的分开
recall.png    RAG把k从1加到10，块召回和答题命中各涨到哪；search和map的水平线

用法（在本目录下）：
    uv run plots.py

数据来自 data/results.json 和 data/retrieval.json，同一次运行留下的；
图片写到 toyllm_book3/images/ch13/。
"""

import json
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
OUT = HERE.parents[2] / "images" / "ch13"

BLUE = "#9DB4CE"
ORANGE = "#E8B48C"
GREEN = "#A8C4A2"
GREY = "#B8B8B8"
DARK = "#555555"

LABELS = {"rag1": "RAG k=1", "rag3": "RAG k=3", "rag": "RAG k=5",
          "rag10": "RAG k=10", "search": "agentic search", "map": "repo map"}
ORDER = ["rag1", "rag3", "rag", "rag10", "search", "map"]


def thin(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#E8E8E8", lw=0.6, axis="x")
    ax.set_axisbelow(True)


def tradeoff():
    data = json.loads((DATA / "results.json").read_text())
    rows = {}
    for r in data["records"]:
        row = rows.setdefault(r["mode"], {"n": 0, "hit": 0, "hit_tok": 0,
                                          "miss": 0, "out": 0, "sec": 0.0})
        row["n"] += 1
        row["hit"] += r["hit"]
        row["hit_tok"] += r["usage"]["hit"]
        row["miss"] += r["usage"]["miss"]
        row["out"] += r["usage"]["output"]
        row["sec"] += r["seconds"]

    modes = [m for m in ORDER if m in rows]
    hit_tok = [rows[m]["hit_tok"] / rows[m]["n"] for m in modes]
    miss_tok = [rows[m]["miss"] / rows[m]["n"] for m in modes]
    labels = [LABELS[m] for m in modes]

    total = [hit_tok[i] + miss_tok[i] for i in range(len(modes))]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    y = list(range(len(modes)))[::-1]
    ax.barh(y, total, color=BLUE, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("每题输入词元（各轮相加）", fontsize=8.5)
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(labelsize=8)
    ax.set_xlim(0, max(total) * 1.42)
    thin(ax)
    for i, m in enumerate(modes):
        row = rows[m]
        ax.text(total[i] + 350, y[i],
                f"命中{row['hit']}/{row['n']} · {row['sec'] / row['n']:.1f}s",
                va="center", fontsize=7.5, color=DARK)
    fig.savefig(OUT / "tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def recall():
    data = json.loads((DATA / "results.json").read_text())
    ret = json.loads((DATA / "retrieval.json").read_text())["detail"]
    ks = [1, 3, 5, 10]
    chunk = [sum(1 for d in ret.values()
                 if d["chunk_rank"] and d["chunk_rank"] <= k) for k in ks]

    rows = {}
    for r in data["records"]:
        row = rows.setdefault(r["mode"], [0, 0])
        row[0] += r["hit"]
        row[1] += 1
    answer = [rows[m][0] for m in ("rag1", "rag3", "rag", "rag10")]

    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    ax.bar(ks, chunk, width=0.9, color=GREY, alpha=0.75, label="含答案的块被取到")
    ax.plot(ks, answer, "o-", color=BLUE, lw=1.8, ms=6, label="最后答对")
    ax.axhline(8, color=GREEN, lw=1.2, ls="--")
    ax.text(1.0, 8.14, "agentic search 与 repo map：8/8", fontsize=7.5, color=DARK)
    ax.set_xticks(ks)
    ax.set_yticks([5, 6, 7, 8])
    ax.set_xlabel("取前k块", fontsize=8.5)
    ax.set_ylabel("八题中命中几题", fontsize=8.5)
    ax.set_ylim(4.5, 8.65)
    ax.tick_params(labelsize=8)
    ax.grid(color="#E8E8E8", lw=0.6, axis="y")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.text(1.0, 6.42, "块召回与答题命中完全重合", fontsize=7.5, color="#777777")
    fig.savefig(OUT / "recall.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tradeoff()
    recall()
    print("wrote", OUT / "tradeoff.png", OUT / "recall.png")
