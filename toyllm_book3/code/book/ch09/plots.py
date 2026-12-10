# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""生成第九章的数据图：同一段流式输出，全量重画和差分重画各写了多少字节。

用法（在本目录下）：
    uv run plots.py

数据来自 data/results.json（bench.py 跑出来的，本机，2026-12-09）；
图片写到 toyllm_book3/images/ch09/。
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
OUT = HERE.parents[2] / "images" / "ch09"
ROWS = json.loads((HERE / "data" / "results.json").read_text())

FULL = "#C9A2A2"
DIFF = "#7FA8C9"


def main():
    full, diff = ROWS["full"], ROWS["diff"]
    n = len(full["sizes"])
    xs = list(range(1, n + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.9))

    ax1.plot(xs, full["sizes"], color=FULL, lw=1.4, label="全量重画")
    ax1.plot(xs, diff["sizes"], color=DIFF, lw=1.4, label="差分重画")
    ax1.set_xlabel("帧")
    ax1.set_ylabel("一帧写了多少字节")
    ax1.set_title("每帧的字节", fontsize=10)
    ax1.legend(frameon=False, fontsize=8)
    ax1.spines[["top", "right"]].set_visible(False)

    cf, cd = [], []
    for a, b in zip(full["sizes"], diff["sizes"]):
        cf.append((cf[-1] if cf else 0) + a)
        cd.append((cd[-1] if cd else 0) + b)
    ax2.plot(xs, cf, color=FULL, lw=1.6, label="全量重画")
    ax2.plot(xs, cd, color=DIFF, lw=1.6, label="差分重画")
    ax2.set_xlabel("帧")
    ax2.set_ylabel("累计字节")
    ax2.set_title("累计写出去的字节", fontsize=10)
    ax2.annotate(f"{cf[-1] / 1024:.0f} KB", (n, cf[-1]), textcoords="offset points",
                 xytext=(-6, 6), ha="right", fontsize=8, color=FULL)
    ax2.annotate(f"{cd[-1] / 1024:.0f} KB", (n, cd[-1]), textcoords="offset points",
                 xytext=(-6, -12), ha="right", fontsize=8, color=DIFF)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "bytes.png", bbox_inches="tight")
    print(f"写好了 {OUT / 'bytes.png'}")


if __name__ == "__main__":
    main()
