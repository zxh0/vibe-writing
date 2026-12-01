"""第十一章 · 每次训练把权重改了多少

和第七章的SFT模型比，每个训完的模型目录，算两样：

    线性层    8层的q、k、v、o、gate、up、down合在一起，‖ΔW‖ / ‖W‖
    词嵌入    embed_tokens的‖ΔW‖ / ‖W‖，LoRA碰不到它

LoRA的模型是合并以后的，W + (α/r)·BA，和全量微调的放在一起比。

运行（先从Colab下载runs/<名字>/model；几秒钟）：
    cd code
    uv run python book/ch11/delta_norm.py runs/add-full/model \\
        runs/add-lora/model ...
"""

import argparse
from pathlib import Path

from safetensors.torch import load_file

from config import CODE


def width(s):
    return sum(2 if ord(c) > 0x2e80 else 1 for c in s)


def rjust(s, n):
    """按显示宽度右对齐：一个汉字占两格。"""
    return " " * (n - width(s)) + s


def change(w0, w1, keys):
    """几个矩阵合在一起的‖ΔW‖ / ‖W‖。"""
    num = sum((w1[k] - w0[k]).float().pow(2).sum() for k in keys)
    den = sum(w0[k].float().pow(2).sum() for k in keys)
    return (num / den).sqrt().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--base", type=Path,
                    default=CODE / "runs" / "sft" / "model")
    args = ap.parse_args()
    w0 = load_file(args.base / "model.safetensors")
    linear = [k for k, w in w0.items() if w.dim() == 2 and "embed" not in k]
    embed = [k for k in w0 if "embed_tokens" in k]

    print("模型" + " " * 10 + rjust("线性层", 10) + rjust("词嵌入", 10))
    for path in args.models:
        w1 = load_file(path / "model.safetensors")
        print(f"{path.parent.name:<14}{change(w0, w1, linear):>10.1%}"
              f"{change(w0, w1, embed):>10.1%}")


if __name__ == "__main__":
    main()
