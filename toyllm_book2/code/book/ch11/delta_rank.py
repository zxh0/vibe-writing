"""第十一章 · 全量微调改了的那部分，秩高不高

全量微调前后各有一份权重，相减得到每个矩阵的更新量ΔW。对ΔW做奇异值
分解，奇异值的平方加起来是ΔW所有数的平方和；前k个奇异值占了多少，
就是用一个秩为k的矩阵近似ΔW，能留下多少。

每类矩阵（8层取平均）打印三样：

    改了多少    ‖ΔW‖ / ‖W‖
    前8个、前32个奇异值占的比例
    同样形状的随机矩阵，前8个占的比例，当参照

运行（先训好runs/add-full；在CPU上几秒钟）：
    cd code
    uv run python book/ch11/delta_rank.py
"""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from config import CODE

KINDS = ["q_proj", "k_proj", "v_proj", "o_proj",
         "gate_proj", "up_proj", "down_proj", "embed_tokens"]


def width(s):
    return sum(2 if ord(c) > 0x2e80 else 1 for c in s)


def pad(s, n):
    """按显示宽度补空格：一个汉字占两格。"""
    return s + " " * (n - width(s))


def energy(m, k):
    """前k个奇异值的平方和，占全部的比例。"""
    s = torch.linalg.svdvals(m.double()) ** 2
    return (s[:k].sum() / s.sum()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", type=Path,
                    default=CODE / "runs" / "sft" / "model")
    ap.add_argument("--after", type=Path,
                    default=CODE / "runs" / "add-full" / "model")
    args = ap.parse_args()
    w0 = load_file(args.before / "model.safetensors")
    w1 = load_file(args.after / "model.safetensors")
    torch.manual_seed(0)

    print(pad("矩阵", 14) + pad("形状", 12) + "改了多少   前8个  前32个"
          "  随机前8个")
    for kind in KINDS:
        names = [k for k in w0 if kind in k]
        rel, e8, e32, r8 = [], [], [], []
        for k in names:
            d = w1[k] - w0[k]
            rel.append((d.norm() / w0[k].norm()).item())
            e8.append(energy(d, 8))
            e32.append(energy(d, 32))
            r8.append(energy(torch.randn_like(d), 8))
        shape = "×".join(map(str, w0[names[0]].shape))
        n = len(names)
        print(f"{kind:<14}{shape:<12}{sum(rel) / n:>8.1%}"
              f"{sum(e8) / n:>8.0%}{sum(e32) / n:>8.0%}{sum(r8) / n:>11.0%}")


if __name__ == "__main__":
    main()
