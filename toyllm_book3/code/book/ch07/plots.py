# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""生成第七章的数据图：同一句话在三套协议里被拆成多少个事件。

数据来自 data/events.json（events.py 跑出来的，2026-12-08）。
事件按用途分三类，颜色越好越细：内容碎片、结构事件、元信息与收尾。
图片写到 toyllm_book3/images/ch07/。

用法（在本目录下）：
    uv run plots.py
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
OUT = HERE.parents[2] / "images" / "ch07"
COUNTS = json.loads((HERE / "data" / "events.json").read_text())

DELTA = "#A7D3B0"        # 内容碎片
STRUCT = "#F3C9A0"       # 结构事件
META = "#D8DEE9"         # 元信息与收尾

DELTA_NAMES = {"chunk", "content_block_delta", "response.output_text.delta",
               "response.reasoning_text.delta"}
STRUCT_NAMES = {"content_block_start", "content_block_stop",
                "response.output_item.added", "response.output_item.done",
                "response.content_part.added", "response.content_part.done"}


def bucket(kind):
    if kind in DELTA_NAMES:
        return "delta"
    if kind in STRUCT_NAMES:
        return "struct"
    return "meta"


def main():
    rows = []
    for name in ("chat", "messages", "responses"):
        parts = {"delta": 0, "struct": 0, "meta": 0}
        for kind, n in COUNTS[name].items():
            parts[bucket(kind)] += n
        rows.append((name, parts, len(COUNTS[name])))

    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    labels = []
    for i, (name, parts, kinds) in enumerate(rows):
        y = len(rows) - 1 - i
        left = 0
        for key, color in (("delta", DELTA), ("struct", STRUCT), ("meta", META)):
            if not parts[key]:
                continue
            ax.barh(y, parts[key], 0.5, left=left, color=color,
                    edgecolor="white", linewidth=0.8)
            left += parts[key]
        total = sum(parts.values())
        labels.append(f"{name}（{kinds} 种事件）")
        ax.text(left + 4, y, f"{total} 个", va="center", fontsize=8.5,
                color="#444444")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels[::-1], fontsize=9, color="#333333")
    ax.set_xlabel("同一句回答被拆成的事件数", fontsize=9, color="#444444", labelpad=4)
    ax.set_xlim(0, 400)
    ax.tick_params(axis="x", labelsize=8, colors="#444444")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#EEEEEE", linewidth=0.6)
    ax.set_axisbelow(True)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (DELTA, STRUCT, META)]
    ax.legend(handles, ["内容碎片（正文与思考）", "结构事件（块的开始与结束）",
                        "元信息与收尾（创建、保活、结束、用量）"],
              fontsize=7.5, frameon=False, ncol=1, loc="upper right",
              bbox_to_anchor=(1.02, -0.46))
    fig.tight_layout()
    fig.savefig(OUT / "events.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "events.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
