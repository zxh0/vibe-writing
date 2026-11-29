"""第十三章 · HellaSwag：四个结尾，挑对数概率最高的

每道题是一段情境（多半来自视频的字幕）和四个结尾，只有一个合理。不让
模型写答案，而是把四个结尾分别接在情境后面，各算一次对数概率：

    acc       挑对数概率之和最高的那个
    acc_norm  先除以结尾的字符数，再挑最高的

长的结尾词元多，对数概率加起来天然更低，acc偏向短结尾；除以长度以后，
比的是“平均每个字有多顺”。情境和结尾的预处理照抄lm-evaluation-harness，
分数才和公开的表格对得上。

运行（在CPU上，前--n道题，Qwen3-0.6B两三分钟）：
    cd code
    uv run python book/ch13/hellaswag.py models/SmolLM2-135M \\
        models/Qwen3-0.6B runs/pretrain/model
"""

import argparse
import math
import re
import textwrap
from pathlib import Path

import pyarrow.parquet as pq

from config import DATA
from lm import LM


def clean(text):
    """lm-evaluation-harness的预处理：去掉[title]这类标记和多余的空格。"""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def load(n):
    rows = pq.read_table(DATA / "bench" / "hellaswag_val.parquet").to_pylist()
    out = []
    for r in rows[:n]:
        ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
        out.append({"query": clean(r["activity_label"] + ": " + ctx),
                    "endings": [clean(e) for e in r["endings"]],
                    "label": int(r["label"])})
    return out


def stderr(p, n):
    """正确率的标准误差：n道题上量出p，真值大约在p ± 2倍它之间。"""
    return math.sqrt(p * (1 - p) / n)


def evaluate(lm, items, show=0):
    right, right_norm = 0, 0
    for k, item in enumerate(items):
        conts = [" " + e for e in item["endings"]]
        scores = [lp for lp, _ in lm.score(item["query"], conts)]
        norm = [lp / len(c) for lp, c in zip(scores, conts)]
        pick = max(range(4), key=lambda i: scores[i])
        pick_norm = max(range(4), key=lambda i: norm[i])
        right += pick == item["label"]
        right_norm += pick_norm == item["label"]
        if k < show:
            print("\n" + textwrap.fill(item["query"], 76))
            for i, e in enumerate(item["endings"]):
                mark = "✓" if i == item["label"] else " "
                print(f"  {mark} {scores[i]:7.2f}  {norm[i]:6.3f}  "
                      f"{len(conts[i]):>3}字  {e[:44]}")
    return right / len(items), right_norm / len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--n", type=int, default=500, help="前几道题")
    ap.add_argument("--show", type=int, default=0,
                    help="打印前几道题每个结尾的分数（只对第一个模型）")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    items = load(args.n)
    print(f"HellaSwag验证集前{len(items)}道题，随机猜是25%")
    results = []
    for i, path in enumerate(args.models):
        lm = LM(path, args.device)
        acc, acc_norm = evaluate(lm, items, args.show if i == 0 else 0)
        results.append((lm.name, acc, acc_norm))
    se = stderr(0.5, len(items))
    print(f"\n{'':<16}{'acc':>8}{'acc_norm':>10}   （标准误差最大{se:.1%}）")
    for name, acc, acc_norm in results:
        print(f"{name:<16}{acc:>8.1%}{acc_norm:>10.1%}")


if __name__ == "__main__":
    main()
