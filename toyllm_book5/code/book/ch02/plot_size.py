# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""画y = x + 1的耗时随数据量的变化，以及几条参考线。

    uv run book/ch02/plot_size.py

读code/data/ch02/t4/launch.json，写images/ch02/size.png。横轴是读写的字节数，
纵轴是耗时，都取对数。三条参考线：CPU发出一个kernel的时间、GPU执行一个
最小kernel的时间（都来自同一个json的第一组实验），以及按最大的那个点的
带宽搬数据所需的时间。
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
DATA = ROOT / "code" / "data" / "ch02" / "t4" / "launch.json"
OUT = ROOT / "images" / "ch02" / "size.png"

POINT = "#9BB7DA"
LINE = "#E0A060"
GREY = "#888888"


def main():
    d = json.loads(DATA.read_text())
    xs = [r["bytes"] for r in d["sweep"]]
    ts = [r["seconds"] * 1e6 for r in d["sweep"]]
    issue = d["ladder"]["GPU上 y.add_(1)，CPU这边"] * 1e6
    kernel = d["ladder"]["GPU上每个kernel本身（CUDA Graph）"] * 1e6
    bw = xs[-1] / (ts[-1] / 1e6)                         # 字节每秒

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(xs, ts, "o-", color=POINT, markersize=5, linewidth=1.5,
            label="实测：CUDA事件，20次取中位数", zorder=3)
    ax.plot(xs, [x / bw * 1e6 for x in xs], "--", color=LINE, linewidth=1.2,
            label=f"只算搬数据：每秒{bw / 1e9:.0f}GB")
    ax.axhline(issue, color=GREY, linestyle=":", linewidth=1.2)
    ax.text(xs[0], issue * 1.15, f"CPU发出一个kernel：{issue:.1f}us",
            fontsize=8.5, color="#444444")
    ax.axhline(kernel, color=GREY, linestyle="-.", linewidth=1.0)
    ax.text(xs[0], kernel * 1.15, f"GPU执行一个最小的kernel：{kernel:.2f}us",
            fontsize=8.5, color="#444444")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("读写的字节数")
    ax.set_ylabel("耗时（微秒）")
    ticks = [8, 2**10, 2**15, 2**20, 2**25, 2**29]
    ax.set_xticks(ticks, ["8B", "1KiB", "32KiB", "1MiB", "32MiB", "512MiB"])
    ax.set_ylim(1, 5000)
    ax.grid(True, which="major", color="#eeeeee", linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"写到了 {OUT}")


if __name__ == "__main__":
    main()
