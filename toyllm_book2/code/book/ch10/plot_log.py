# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib"]
# ///
"""第十章 · 画三个学生的loss曲线

读runs/distill*/log.jsonl（从Colab上下载下来），画一张图，存到书的
images/ch10/loss.png：

    左  训练loss，20步平均
    右  验证loss，每30步一次；每个学生用的是自己那一份的验证集

运行：
    cd code
    uv run book/ch10/plot_log.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE = Path(__file__).resolve().parent.parent.parent
RUNS = CODE / "runs"
IMAGES = CODE.parent / "images" / "ch10"

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC",
                                   "Heiti SC", "Noto Sans CJK SC",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

STUDENTS = [("distill", "老师的回答，16,387个问题"),
            ("distill-orig", "原来的回答，16,387个问题"),
            ("distill-5k", "老师的回答，5,000个问题")]


def smooth(ys, k=20):
    """前k个点的滑动平均。"""
    out, acc = [], []
    for y in ys:
        acc.append(y)
        acc = acc[-k:]
        out.append(sum(acc) / len(acc))
    return out


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for k, (name, label) in enumerate(STUDENTS):
        recs = [json.loads(line) for line in (RUNS / name / "log.jsonl").open()]
        pts = [(r["step"], r["loss"]) for r in recs if "loss" in r]
        axes[0].plot([p[0] for p in pts], smooth([p[1] for p in pts]),
                     color=f"C{k}", label=label)
        pts = [(r["step"], r["val_loss"]) for r in recs if "val_loss" in r]
        axes[1].plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=3,
                     color=f"C{k}", label=label)
    axes[0].set_title("训练loss（20步平均）")
    axes[1].set_title("验证loss（各自的验证集）")
    for ax in axes:
        ax.set_xlabel("步数")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(IMAGES / "loss.png", dpi=150)
    print(f"写出 {IMAGES / 'loss.png'}")


if __name__ == "__main__":
    main()
