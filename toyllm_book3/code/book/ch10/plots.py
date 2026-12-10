# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""生成第十章的两张数据图。

sizes.png：各家系统提示词的词元数，从 43 到 4,690，跨两个数量级。
choice.png：三份提示词下，读文件走的是 read_file 还是 bash 里的 cat；
            以及只读任务上忍不住动手的次数。

用法（在本目录下）：
    uv run plots.py

数据来自 data/counts.json（count.py 数出来的）与 results.json（bench.py
跑出来的），都是 2026-12-09 这一次；图片写到 toyllm_book3/images/ch10/。
"""

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "images" / "ch10"
COUNTS = json.loads((HERE / "data" / "counts.json").read_text())
RUNS = json.loads((HERE / "data" / "results.json").read_text())

GREY = "#B8B8B8"
BLUE = "#9DB4CE"
ORANGE = "#E8B48C"
DARK = "#555555"


def sizes():
    rows = [
        ("mini-swe-agent 的 system", COUNTS["mini-swe-agent 系统提示词"]["tokens"]),
        ("本书 一句话版", COUNTS["本书 一句话"]["tokens"]),
        ("本书 正式版", COUNTS["本书 正式版"]["tokens"]),
        ("mini-swe-agent 第一条用户消息", COUNTS["mini-swe-agent 第一条用户消息"]["tokens"]),
        ("Codex 上一代（GPT-5）", COUNTS["codex-gpt-5-codex.md"]["tokens"]),
        ("Codex 专用版（GPT-5.2 Codex）", COUNTS["codex-gpt-5.2-codex.md"]["tokens"]),
        ("Codex 通用版（GPT-5.2）", COUNTS["codex-gpt-5.2.md"]["tokens"]),
    ]
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    ys = range(len(rows))
    vals = [v for _, v in rows]
    colors = [BLUE if "本书" in n else GREY for n, _ in rows]
    ax.barh(list(ys), vals, color=colors, height=0.62)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([n for n, _ in rows], fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(20, 9000)
    ax.set_xlabel("词元（对数刻度）", fontsize=8.5)
    for y, v in zip(ys, vals):
        ax.text(v * 1.12, y, f"{v:,}", va="center", fontsize=8.5, color="#333333")
    ax.tick_params(axis="x", labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#E5E5E5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "sizes.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def choice():
    groups = ["terse", "full", "full2"]
    labels = ["一句话版", "正式版", "正式版（改过一句）"]
    readf = [sum(r["tool_counts"]["read_file"] for r in RUNS if r["prompt"] == g) for g in groups]
    cat = [sum(1 for r in RUNS if r["prompt"] == g for c in r["calls"]
               if c["name"] == "bash" and "cat " in c["args"].get("command", "")) for g in groups]
    touch = [sum(1 for r in RUNS if r["prompt"] == g and r["task_name"] == "只读" and r["changed"])
             for g in groups]

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.3), gridspec_kw={"width_ratios": [1.55, 1]})
    w = 0.36
    xs = range(len(groups))
    a.bar([x - w / 2 for x in xs], readf, w, label="read_file", color=BLUE)
    a.bar([x + w / 2 for x in xs], cat, w, label="bash 里的 cat", color=ORANGE)
    for x, v in zip(xs, readf):
        a.text(x - w / 2, v + 0.3, str(v), ha="center", fontsize=8)
    for x, v in zip(xs, cat):
        a.text(x + w / 2, v + 0.3, str(v), ha="center", fontsize=8)
    a.set_xticks(list(xs))
    a.set_xticklabels(labels, fontsize=8)
    a.set_ylabel("8 次运行里的调用次数", fontsize=8)
    a.set_ylim(0, max(readf + cat) + 2)
    a.legend(fontsize=8, frameon=False, loc="upper left")
    a.tick_params(axis="y", labelsize=8)
    a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.set_title("读文件用哪个工具", fontsize=9, color=DARK)

    b.bar(xs, touch, 0.5, color=[GREY, BLUE, BLUE])
    for x, v in zip(xs, touch):
        b.text(x, v + 0.06, f"{v}/2", ha="center", fontsize=8)
    b.set_xticks(list(xs))
    b.set_xticklabels(["一句话", "正式", "改过"], fontsize=8)
    b.set_ylim(0, 2.6)
    b.set_yticks([0, 1, 2])
    b.set_ylabel("只读任务上动了文件", fontsize=8)
    b.tick_params(axis="y", labelsize=8)
    for s in ("top", "right"):
        b.spines[s].set_visible(False)
    b.set_title("让它只看、别改", fontsize=9, color=DARK)

    fig.tight_layout()
    fig.savefig(OUT / "choice.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    sizes()
    choice()
    print("写到", OUT)
