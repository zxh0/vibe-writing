# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib"]
# ///
"""第十一章 · 画正确率曲线

读runs/add-*/log.jsonl和runs/lora-*/log.jsonl（从Colab上下载下来），
画一张图，存到书的images/ch11/acc.png。三幅都是3位数加法的贪婪正确率，
每100步量一次：

    左  全量微调和LoRA（秩8，学习率1e-3），外加用全量微调的学习率1e-4
        训的LoRA
    中  LoRA的秩：1、4、8、64
    右  LoRA加在哪些层：只加q、v，注意力的4个，FFN的3个，全部7个

运行：
    cd code
    uv run book/ch11/plot_log.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE = Path(__file__).resolve().parent.parent.parent
RUNS = CODE / "runs"
IMAGES = CODE.parent / "images" / "ch11"

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC",
                                   "Heiti SC", "Noto Sans CJK SC",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PANELS = [
    ("全量微调和LoRA", [("add-full", "全量微调"),
                        ("add-lora", "LoRA"),
                        ("lora-lr1e-4", "LoRA，学习率1e-4")]),
    ("LoRA的秩", [("lora-r1", "r = 1"), ("lora-r4", "r = 4"),
                  ("add-lora", "r = 8"), ("lora-r64", "r = 64")]),
    ("LoRA加在哪些层", [("lora-qv", "q、v"), ("lora-attn", "注意力"),
                        ("lora-mlp", "FFN"), ("add-lora", "全部")]),
]


def accuracy(name, d=3):
    recs = [json.loads(line) for line in (RUNS / name / "log.jsonl").open()]
    pts = [(r["step"], 100 * r["acc"][str(d)]) for r in recs if "acc" in r]
    return [p[0] for p in pts], [p[1] for p in pts]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for ax, (title, runs) in zip(axes, PANELS):
        for name, label in runs:
            ax.plot(*accuracy(name), "o-", ms=3, label=label)
        ax.set_title(title)
        ax.set_xlabel("步数")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("3位数加法的正确率（%）")
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(IMAGES / "acc.png", dpi=150)
    print(f"写出 {IMAGES / 'acc.png'}")


if __name__ == "__main__":
    main()
