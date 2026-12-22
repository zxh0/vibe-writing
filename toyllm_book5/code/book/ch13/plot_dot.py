# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""画tl.dot的矩阵乘法在各种块大小下的速度。

    uv run book/ch13/plot_dot.py

读code/data/ch13_t4/dot.json，写images/ch13/dot.png。每组是一种BM x BN，
颜色是每次乘几列（BK），深浅是每个程序几个warp。autotune挑中的那一种，
在柱子上标出来。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB",
                                   "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "code" / "data" / "ch13_t4" / "dot.json"
OUT = ROOT / "images" / "ch13" / "dot.png"
COL = {16: "#5B8DB8", 32: "#E0A060", 64: "#7FB58A"}
PICKED = dict(bm=64, bn=64, bk=32, warps=4)            # dot.txt的第三部分


def main():
    res = json.loads(DATA.read_text())
    blocks = list(dict.fromkeys((r["bm"], r["bn"]) for r in res))
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for r in res:
        if r["tflops"] is None:
            continue
        i = blocks.index((r["bm"], r["bn"]))
        j = [16, 32, 64].index(r["bk"]) * 2 + (r["warps"] == 8)
        x = i + (j - 2.5) * 0.14
        ax.bar(x, r["tflops"], width=0.13, color=COL[r["bk"]],
               alpha=0.55 if r["warps"] == 8 else 1.0,
               label=f"BK={r['bk']}，{r['warps']}个warp" if i == 0 else None)
        if all(r[k] == v for k, v in PICKED.items()):
            ax.annotate("autotune挑中", (x, r["tflops"]), xytext=(x + 0.02, 1.42),
                        ha="left", fontsize=8,
                        arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xticks(range(len(blocks)), [f"{a}x{b}" for a, b in blocks])
    ax.set_xlabel("一个程序算输出的多大一块（BM x BN）", fontsize=9)
    ax.set_ylabel("TFLOPS", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)


if __name__ == "__main__":
    main()
