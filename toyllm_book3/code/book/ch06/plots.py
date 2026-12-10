# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""生成第六章的数据图：一次流式回复的时间花在哪，以及chunk到达得多不均匀。

用法（在本目录下）：
    uv run plots.py

数据来自 data/results.json（measure.py 跑出来的，2026-12-07，
每个用例两遍取平均）；图片写到 toyllm_book3/images/ch06/。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "images" / "ch06"
ROWS = json.loads((HERE / "data" / "results.json").read_text())

CONNECT = "#D8DEE9"
PREFILL = "#F3C9A0"
THINK = "#C9B6E4"
WRITE = "#A7D3B0"

CASES = [("in_0", "39"), ("in_2k", "1,241"), ("in_8k", "4,776"),
         ("in_32k", "18,916"), ("out_300", "48"), ("out_800", "48")]


def mean(case, key):
    vals = [(r[key] or 0) for r in ROWS if r["case"] == case]
    return sum(vals) / len(vals)


def timeline():
    rows = []
    for case, prompt in CASES:
        byte, reason, content, last = (mean(case, "first_byte"),
                                       mean(case, "first_reason"),
                                       mean(case, "first_content"),
                                       mean(case, "last"))
        rows.append((case, prompt, byte, reason - byte, content - reason,
                     last - content))

    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    labels = []
    for i, (case, prompt, connect, prefill, think, write) in enumerate(rows):
        y = len(rows) - 1 - i
        left = 0
        for width, color in ((connect, CONNECT), (prefill, PREFILL),
                             (think, THINK), (write, WRITE)):
            ax.barh(y, width, 0.58, left=left, color=color,
                    edgecolor="white", linewidth=0.8)
            left += width
        labels.append(f"{prompt} 词元输入 / 约 {int(mean(case, 'output_tokens'))} 词元输出")
        ax.text(left + 0.05, y, f"{left:.2f}s", va="center", fontsize=8,
                color="#555555")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels[::-1], fontsize=8, color="#333333")
    ax.set_xlabel("从发出请求算起（秒）", fontsize=9, color="#444444")
    ax.set_xlim(0, 8.2)
    ax.tick_params(axis="x", labelsize=8, colors="#444444")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#EEEEEE", linewidth=0.6)
    ax.set_axisbelow(True)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c)
               for c in (CONNECT, PREFILL, THINK, WRITE)]
    ax.legend(handles, ["连接与首个空chunk", "预填（输入变长就变久）",
                        "思考（模型自己决定长度）", "正文（约180词元/秒）"],
              fontsize=7.5, frameon=False, ncol=2, loc="lower right",
              bbox_to_anchor=(1.0, -0.42))
    fig.tight_layout()
    fig.savefig(OUT / "timing.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def staircase():
    row = [r for r in ROWS if r["case"] == "out_800"][0]
    arrivals = row["arrivals"]
    t = arrivals
    n = list(range(1, len(t) + 1))
    gaps = [arrivals[i + 1] - arrivals[i] for i in range(len(arrivals) - 1)]

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.step(t, n, where="post", color="#5B8C6E", linewidth=1.3)
    ax.set_xlabel("从发出请求算起（秒）", fontsize=9, color="#444444")
    ax.set_ylabel("累计收到的chunk", fontsize=9, color="#444444")
    ax.tick_params(axis="both", labelsize=8, colors="#444444")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#EEEEEE", linewidth=0.6)
    ax.set_axisbelow(True)

    longest = max(range(len(gaps)), key=lambda i: gaps[i])
    ax.annotate(f"最长的停顿 {gaps[longest]:.2f}s：\n这一个空chunk之后，服务器去预填和思考了",
                xy=((arrivals[longest] + arrivals[longest + 1]) / 2, 1),
                xytext=(1.05, 380),
                fontsize=8, color="#444444",
                arrowprops=dict(arrowstyle="-", color="#999999", linewidth=0.8))
    quiet = sum(1 for g in gaps if g < 0.005)
    ax.text(0.55, 0.22, f"{quiet} 个间隔不到 5ms（共 {len(gaps)} 个）\n"
                         f"也就是说，chunk是一簇一簇到的",
            transform=ax.transAxes, fontsize=8, color="#555555", va="top")
    fig.tight_layout()
    fig.savefig(OUT / "burst.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    timeline()
    staircase()
    print("wrote", OUT)
