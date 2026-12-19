# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""从trace_decode.py存下的chrome trace画一次decode的时间线。

    uv run book/ch01/plot_timeline.py

读code/data/ch01/t4/trace_float32.json，写images/ch01/timeline.png。
上图是完整的一步decode，下图放大其中一层。每张图两行：上面一行是CPU，
每段是model.py里的一个算子函数；下面一行是GPU，每段是一个kernel，
颜色是它所属的算子。颜色和draw/ch01.drawio的结构图一致。
注意：开着profiler，CPU这边比平时慢了大约3倍，kernel的时间不受影响。
"""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB",
                                   "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

ROOT = Path(__file__).resolve().parents[3]
TRACE = ROOT / "code" / "data" / "ch01" / "t4" / "trace_float32.json"
OUT = ROOT / "images" / "ch01" / "timeline.png"
LAYER = 15      # 下图放大第几层（从0数）

COL = {"embedding": "#B5D9E8", "rms_norm": "#9BB7DA", "linear": "#F2C58C",
       "rope": "#A7D3B0", "cache_write": "#D7B5E0", "attention": "#E58C8C",
       "silu_mul": "#F7E08C", "add": "#BFBFBF", "lm_head": "#E0A060"}


def load():
    ev = json.loads(TRACE.read_text())["traceEvents"]
    ev = [e for e in ev if e.get("ph") == "X"]
    steps = sorted((e for e in ev if e["name"] == "decode_step"
                    and e["cat"] == "user_annotation"), key=lambda e: e["ts"])
    durs = [s["dur"] for s in steps]
    step = steps[durs.index(statistics.median_low(durs))]   # 取耗时居中的一步
    t0, t1 = step["ts"], step["ts"] + step["dur"]

    def inside(e):
        return t0 <= e["ts"] <= t1

    cpu = sorted((e for e in ev if e["cat"] == "user_annotation"
                  and e["name"] in COL and inside(e)), key=lambda e: e["ts"])
    gpu_ops = [e for e in ev if e["cat"] == "gpu_user_annotation"
               and e["name"] in COL and inside(e)]
    kernels = []
    for k in ev:
        if k["cat"] != "kernel" or not inside(k):
            continue
        owner = [a for a in gpu_ops
                 if a["ts"] <= k["ts"] <= a["ts"] + a["dur"]]
        name = min(owner, key=lambda a: a["dur"])["name"] if owner else None
        kernels.append((k["ts"], k["dur"], name))
    return t0, t1, cpu, kernels


def draw(ax, t0, lo, hi, cpu, kernels, unit):
    """在[lo, hi)这段时间里画两行，横坐标以t0为零点，单位unit（微秒）。"""
    def bar(y, spans):
        for ts, dur, name in spans:
            if ts + dur < lo or ts > hi:
                continue
            ax.broken_barh([((ts - t0) / unit, max(dur, 0.5) / unit)],
                           (y - 0.35, 0.7), color=COL.get(name, "#888888"),
                           linewidth=0)
    bar(1, [(e["ts"], e["dur"], e["name"]) for e in cpu])
    bar(0, kernels)
    ax.set_yticks([1, 0], ["CPU", "GPU"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim((lo - t0) / unit, (hi - t0) / unit)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main():
    t0, t1, cpu, kernels = load()
    busy = sum(d for _, d, _ in kernels)
    norms = [e for e in cpu if e["name"] == "rms_norm"]
    lo = norms[2 * LAYER]["ts"]
    hi = norms[2 * LAYER + 2]["ts"]
    layer_busy = sum(d for ts, d, _ in kernels if lo <= ts < hi)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 3.6),
                                 gridspec_kw={"hspace": 0.9})
    draw(a1, t0, t0, t1, cpu, kernels, 1000)
    a1.set_xlabel("毫秒", fontsize=9)
    a1.set_title(f"一步decode：{(t1 - t0) / 1000:.1f}ms，"
                 f"GPU在算的时间{busy / 1000:.1f}ms，{len(kernels)}个kernel",
                 fontsize=10, loc="left")
    a1.axvspan((lo - t0) / 1000, (hi - t0) / 1000, color="#000000",
               alpha=0.08, linewidth=0)
    draw(a2, t0, lo, hi, cpu, kernels, 1000)
    a2.set_xlabel("毫秒", fontsize=9)
    n = sum(1 for ts, _, _ in kernels if lo <= ts < hi)
    a2.set_title(f"放大第{LAYER + 1}层（上图灰色的一段）：{(hi - lo) / 1000:.2f}ms，"
                 f"GPU在算的时间{layer_busy / 1000:.2f}ms，{n}个kernel",
                 fontsize=10, loc="left")
    handles = [Patch(color=c, label=k) for k, c in COL.items()]
    fig.legend(handles=handles, loc="lower center", ncol=9, fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, -0.1),
               handlelength=1.2, columnspacing=1.0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"写到了 {OUT}")
    print(f"整步 {(t1 - t0) / 1000:.2f}ms，GPU {busy / 1000:.2f}ms，"
          f"{len(kernels)}个kernel；第{LAYER + 1}层 {(hi - lo) / 1000:.2f}ms，"
          f"GPU {layer_busy / 1000:.2f}ms，{n}个kernel")
    print(f"没归到任何算子的kernel：{sum(1 for k in kernels if k[2] is None)}个")


if __name__ == "__main__":
    main()
