"""第十三章 · GSM8K：让模型写出解题过程，再从回答里抠出答案

生成题没法比对数概率，只能让模型写，再从写出的文字里找答案，和标准
答案比。找答案的规则一换，分数就变。这里用三种规则给同一份回答打分：

    ####      回答里“#### 数字”的那个数，GSM8K标准答案自己的格式
    boxed     \\boxed{...}里的数，Qwen系列习惯的格式
    最后一个数  回答里出现的最后一个数，最宽松

两种问法：

    5-shot     “Question: …\\nAnswer: …#### 答案”的例题5道，再出题，
               写到下一个“Question:”为止。例题取训练集的前5道
    对话模板   Qwen3的对话模板，关掉思考，按Qwen的惯例请它一步步推理、
               把答案放进\\boxed{}

运行（在CPU上，--n 50时Qwen3-0.6B二十分钟左右）：
    cd code
    uv run python book/ch13/gsm8k.py models/SmolLM2-135M models/Qwen3-0.6B
"""

import argparse
import re
from pathlib import Path

import pyarrow.parquet as pq

from config import DATA
from lm import LM

NUM = r"-?[\d,]*\.?\d+"


def width(s):
    return sum(2 if ord(c) > 0x2e80 else 1 for c in s)


def rjust(s, n):
    return " " * (n - width(s)) + s


def number(s):
    """'1,234' → 1234.0；认不出就是None。"""
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def extract(text):
    """三种规则各抠出一个数，抠不到是None。"""
    out = {}
    m = re.search(rf"####\s*({NUM})", text)
    out["####"] = number(m.group(1)) if m else None
    m = re.findall(rf"\\boxed\{{\s*\\?\$?({NUM})", text)
    out["boxed"] = number(m[-1]) if m else None
    m = re.findall(NUM, text)
    out["最后一个数"] = number(m[-1]) if m else None
    return out


def few_shot_prompt(shots, q):
    blocks = [f"Question: {s['question']}\nAnswer: {s['answer']}\n\n"
              for s in shots]
    return "".join(blocks) + f"Question: {q}\nAnswer:"


def chat_prompt(q):
    user = (f"{q}\nPlease reason step by step, and put your final answer "
            "within \\boxed{}.")
    return (f"<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--n", type=int, default=50, help="测试集前几道题")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--show", type=int, default=1, help="每种问法打印几个回答")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    test = pq.read_table(DATA / "bench" / "gsm8k_test.parquet").to_pylist()
    train = pq.read_table(DATA / "bench" / "gsm8k_train.parquet").to_pylist()
    test, shots = test[:args.n], train[:5]
    gold = [number(r["answer"].split("####")[-1].strip()) for r in test]
    print(f"GSM8K测试集前{len(test)}道题")

    rows = []
    for path in args.models:
        lm = LM(path, args.device)
        ways = {"5-shot": ([few_shot_prompt(shots, r["question"])
                            for r in test], 256, ["Question:", "\n\n\n"])}
        if lm.chat_template and "<|im_start|>" in lm.chat_template:
            ways["对话模板"] = ([chat_prompt(r["question"]) for r in test],
                                512, [])
        for way, (prompts, max_new, stop) in ways.items():
            answers = []
            for i in range(0, len(prompts), args.batch):
                answers += lm.generate(prompts[i:i + args.batch], max_new,
                                       stop)
            for a in answers[:args.show]:
                print(f"\n[{lm.name}，{way}]\n{a.strip()[-400:]}")
            got = [extract(a) for a in answers]
            acc = {rule: sum(g[rule] == y for g, y in zip(got, gold))
                   / len(test) for rule in got[0]}
            rows.append((lm.name, way, acc))
            print(f"\n{lm.name} {way}：" + "，".join(
                f"{k} {v:.0%}" for k, v in acc.items()), flush=True)

    rules = list(rows[0][2])
    print("\n" + " " * 26 + "".join(rjust(r, 12) for r in rules))
    for name, way, acc in rows:
        print(f"{name:<14}" + way + " " * (12 - width(way))
              + "".join(f"{acc[r]:>12.0%}" for r in rules))


if __name__ == "__main__":
    main()
