# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""画T4的roofline图，fp16，标出decode的每个算子和gate线性层随T的变化。

    uv run book/ch03/plot_roofline.py

读code/data/ch03/t4/measure.json，写images/ch03/roofline.png。横轴是算术强度
（每读写一个字节做几次运算），纵轴是实际达到的算力，都取对数。两条屋顶：
实测的拷贝带宽那条斜线，和NVIDIA公布的fp16峰值算力那条横线；再画一条
实测的矩阵乘法算力作参照。不做运算的算子（embedding、cache_write）画不上去。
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
DATA = ROOT / "code" / "data" / "ch03" / "t4" / "measure.json"
OUT = ROOT / "images" / "ch03" / "roofline.png"
PEAK = 65e12

COL = {"rms_norm": "#9BB7DA", "linear": "#F2C58C", "rope": "#A7D3B0",
       "attention": "#E58C8C", "silu_mul": "#F7E08C", "add": "#BFBFBF",
       "lm_head": "#E0A060"}


def main():
    run = next(r for r in json.loads(DATA.read_text())
               if r["dtype"] == "float16")
    bw = run["bw"]
    best = max(g["flops"] / g["seconds"] for g in run["gemm"])

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    xs = [10 ** (i / 10) for i in range(-20, 31)]
    ax.plot(xs, [min(x * bw, PEAK) for x in xs], color="#333333", lw=1.6)
    ax.axhline(best, color="#888888", ls="--", lw=1.0)
    ax.text(0.012, PEAK * 1.25, f"fp16峰值（规格）{PEAK / 1e12:.0f}TFLOPS",
            fontsize=8, color="#333333")
    ax.text(0.012, best * 0.6, f"实测最快的矩阵乘法 {best / 1e12:.1f}TFLOPS",
            fontsize=8, color="#666666")
    ax.text(0.02, 0.02 * bw * 1.6, f"带宽 {bw / 1e9:.0f}GB/s",
            fontsize=8, color="#333333", rotation=33)

    seen = set()
    for r in run["ops"]:
        if r["flops"] == 0:
            continue
        kind = r["op"].split()[0]
        x, y = r["flops"] / r["bytes"], r["flops"] / r["seconds"]
        ax.scatter(x, y, s=36, color=COL[kind], edgecolor="#555555",
                   linewidth=0.6, zorder=3,
                   label=kind if kind not in seen else None)
        seen.add(kind)

    g = run["gemm"]
    gx = [p["flops"] / p["bytes"] for p in g]
    gy = [p["flops"] / p["seconds"] for p in g]
    ax.plot(gx, gy, "s-", color="#C9853A", ms=4, lw=1.0, zorder=3,
            label="linear gate，T=1到4096")
    for p, x, y in zip(g, gx, gy):
        if p["T"] in (1, 64, 4096):
            ax.annotate(f"T={p['T']}", (x, y), textcoords="offset points",
                        xytext=(6, -10), fontsize=7.5, color="#7a4a10")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.01, 1000)
    ax.set_ylim(3e7, 2e14)
    ax.set_xlabel("算术强度（次运算/字节）")
    ax.set_ylabel("实际达到的算力（次运算/秒）")
    ax.grid(True, which="major", color="#eeeeee", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right", ncol=2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"写到了 {OUT}")


if __name__ == "__main__":
    main()
