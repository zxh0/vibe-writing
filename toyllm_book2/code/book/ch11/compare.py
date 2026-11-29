"""第十一章 · 比一比：学会了多少，忘了多少

每个模型目录量三样：

    加法    1到4位数的贪婪正确率，每种位数200道固定的题
    减法    同上，减法题
    聊天    第七章SFT验证集前--rows行的loss，只算回答。训做题以前是
            第七章的模型自己的水平，训完涨了多少，就是忘了多少

运行（在CPU上，每个模型半分钟左右）：
    cd code
    uv run python book/ch11/compare.py runs/sft/model runs/add-full/model \\
        runs/add-lora/model
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from chat_template import ChatTemplate
from config import DATA
from export import load
from rollout import accuracy, fixed_problems

ROW = 1025
DIGITS = [1, 2, 3, 4]


def width(s):
    return sum(2 if ord(c) > 0x2e80 else 1 for c in s)


def pad(s, n):
    """按显示宽度补空格：一个汉字占两格。"""
    return s + " " * (n - width(s))


@torch.no_grad()
def val_loss(model, rows, mask, B=16):
    """SFT验证集上的loss，只在回答的词元上平均。"""
    device = next(model.parameters()).device
    total, count = 0.0, 0
    for i in range(0, len(rows), B):
        x = torch.from_numpy(rows[i:i + B, :-1].astype(np.int64)).to(device)
        y = torch.from_numpy(rows[i:i + B, 1:].astype(np.int64)).to(device)
        m = torch.from_numpy(mask[i:i + B, 1:].astype(bool)).to(device)
        logits = model(x)[0].float()
        nll = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), y.flatten(), reduction="none")
        total += nll[m.flatten()].sum().item()
        count += m.sum().item()
    return total / count


def name_of(path):
    """runs/add-lora/model → add-lora"""
    return path.parent.name if path.name == "model" else path.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--data", type=Path, default=DATA / "sft",
                    help="第七章的SFT数据目录，用其中的val.bin")
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--n", type=int, default=200, help="每种位数几道题")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    rows = np.fromfile(args.data / "val.bin", dtype=np.uint16)
    rows = rows.reshape(-1, ROW)[:args.rows]
    mask = np.fromfile(args.data / "val_mask.bin", dtype=np.uint8)
    mask = mask.reshape(-1, ROW)[:args.rows]
    tests = {op: fixed_problems(DIGITS, args.n, op) for op in "+-"}

    head = "".join(" " * 3 + f"{d}位" for d in DIGITS)     # 每格6个宽
    print(pad("", 14) + pad(" " * 11 + "加法", 26) + " " * 11 + "减法")
    print(pad("", 14) + pad(head, 26) + pad(head, 26) + "聊天loss")
    for path in args.models:
        model = load(path).to(args.device).eval()
        chat = ChatTemplate(Tokenizer.from_file(str(path / "tokenizer.json")))
        cells = []
        for op in "+-":
            acc = accuracy(model, chat, tests[op], op)
            cells.append("".join(f"{acc[d]:>6.0%}" for d in DIGITS))
        loss = val_loss(model, rows, mask)
        print(f"{name_of(path):<14}{cells[0]:<26}{cells[1]:<26}"
              f"{loss:>8.3f}", flush=True)


if __name__ == "__main__":
    main()
