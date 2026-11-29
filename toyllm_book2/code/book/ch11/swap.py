"""第十一章 · 一个基座，两个LoRA

第七章的SFT模型只读一次。先什么都不挂，量加法和减法；再挂上加法的
LoRA，量一遍；换成减法的LoRA（只换A和B，基座不动），再量一遍；最后
把加法的合并进基座，再挂上减法的，看两个能不能同时用。

运行（先训好runs/add-lora和runs/sub-lora；在CPU上一两分钟）：
    cd code
    uv run python book/ch11/swap.py
"""

import argparse
import time
from pathlib import Path

from tokenizers import Tokenizer

from chat_template import ChatTemplate
from config import CODE
from export import load
from lora import load_adapter, merge_lora
from rollout import accuracy, fixed_problems

DIGITS = [1, 2, 3, 4]


def width(s):
    return sum(2 if ord(c) > 0x2e80 else 1 for c in s)


def pad(s, n):
    """按显示宽度补空格：一个汉字占两格。"""
    return s + " " * (n - width(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path,
                    default=CODE / "runs" / "sft" / "model")
    ap.add_argument("--add", type=Path,
                    default=CODE / "runs" / "add-lora" / "adapter")
    ap.add_argument("--sub", type=Path,
                    default=CODE / "runs" / "sub-lora" / "adapter")
    ap.add_argument("--n", type=int, default=200, help="每种位数几道题")
    args = ap.parse_args()

    model = load(args.base).eval()
    chat = ChatTemplate(Tokenizer.from_file(str(args.base / "tokenizer.json")))
    tests = {op: fixed_problems(DIGITS, args.n, op) for op in "+-"}

    def row(label):
        cells = []
        for op in "+-":
            acc = accuracy(model, chat, tests[op], op)
            cells.append("".join(f"{acc[d]:>6.0%}" for d in DIGITS))
        print(pad(label, 14) + f"{cells[0]:<26}{cells[1]}", flush=True)

    head = "".join(" " * 3 + f"{d}位" for d in DIGITS)     # 每格6个宽
    print(pad("", 14) + pad(" " * 11 + "加法", 26) + " " * 11 + "减法")
    print(pad("", 14) + pad(head, 26) + head)
    row("基座")
    for label, adapter in [("挂加法LoRA", args.add), ("换减法LoRA", args.sub)]:
        t = time.perf_counter()
        load_adapter(model, adapter)
        ms = (time.perf_counter() - t) * 1000
        row(label)
        print(pad("", 14) + f"（换LoRA用了{ms:.0f}毫秒）")
    load_adapter(model, args.add)
    merge_lora(model)
    load_adapter(model, args.sub)
    row("两个都加上")


if __name__ == "__main__":
    main()
