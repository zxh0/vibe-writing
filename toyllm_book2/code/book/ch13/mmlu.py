"""第十三章 · MMLU：同一批题，换一种问法，分数就变

MMLU是57个科目的四选一题。从测试集里随机抽--n道，用四种问法各考一遍：

    字母，0-shot   题目和A、B、C、D四个选项列出来，以“Answer:”结尾，
                   比较下一个词元是“ A”“ B”“ C”“ D”的概率，挑最高的
    字母，5-shot   前面先放同一科目的5道例题和答案，再问
    完形，0-shot   不列选项，“Question: …\\nAnswer:”后面分别接四个选项
                   的原文，比对数概率（除以字符数），和HellaSwag一样
    对话模板       套上模型自己的对话模板，请它只回答一个字母，比较下一个
                   词元是“A”“B”“C”“D”的概率。只对有对话模板的模型做

字母的问法是lm-evaluation-harness的写法；完形是小模型常用的写法，
SmolLM2的技术报告就用它，小模型往往还没学会“看选项、报字母”。

运行（在CPU上，--n 200时Qwen3-0.6B五六分钟）：
    cd code
    uv run python book/ch13/mmlu.py models/SmolLM2-135M models/Qwen3-0.6B \\
        runs/pretrain/model
"""

import argparse
import math
import random
from pathlib import Path

import pyarrow.parquet as pq

from config import DATA
from lm import LM

LETTERS = "ABCD"


def load(n, seed):
    test = pq.read_table(DATA / "bench" / "mmlu_test.parquet").to_pylist()
    dev = pq.read_table(DATA / "bench" / "mmlu_dev.parquet").to_pylist()
    shots = {}
    for r in dev:
        shots.setdefault(r["subject"], []).append(r)
    return random.Random(seed).sample(test, n), shots


def width(s):
    return sum(2 if ord(c) > 0x2e80 else 1 for c in s)


def rjust(s, n):
    return " " * (n - width(s)) + s


def subject_name(s):
    return s.replace("_", " ")


def letter_block(r, with_answer):
    lines = [r["question"].strip()]
    lines += [f"{L}. {c}" for L, c in zip(LETTERS, r["choices"])]
    answer = f" {LETTERS[r['answer']]}\n\n" if with_answer else ""
    return "\n".join(lines) + "\nAnswer:" + answer


def letter_prompt(r, shots):
    head = ("The following are multiple choice questions (with answers) "
            f"about {subject_name(r['subject'])}.\n\n")
    return head + "".join(letter_block(s, True) for s in shots) \
        + letter_block(r, False)


def chat_prompt(lm, r):
    """Qwen3的对话模板，关掉思考：助手的回答从空的<think></think>后面开始。"""
    question = "\n".join([r["question"].strip()] +
                         [f"{L}. {c}" for L, c in zip(LETTERS, r["choices"])])
    user = (f"{question}\n\nAnswer with the letter of the correct choice "
            "only.")
    return (f"<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def ask_letter(lm, prompt, letters):
    ids = [lm.encode(L)[0] for L in letters]
    logp = lm.next_logp(prompt, ids)
    return max(range(4), key=lambda i: logp[i])


def ask_cloze(lm, r):
    context = f"Question: {r['question'].strip()}\nAnswer:"
    conts = [" " + c for c in r["choices"]]
    scores = lm.score(context, conts)
    norm = [lp / len(c) for (lp, _), c in zip(scores, conts)]
    return max(range(4), key=lambda i: norm[i])


def evaluate(lm, items, shots):
    ways = {"字母，0-shot": lambda r: ask_letter(
                lm, letter_prompt(r, []), [" " + L for L in LETTERS]),
            "字母，5-shot": lambda r: ask_letter(
                lm, letter_prompt(r, shots[r["subject"]]),
                [" " + L for L in LETTERS]),
            "完形，0-shot": lambda r: ask_cloze(lm, r)}
    if lm.chat_template and "<|im_start|>" in lm.chat_template:
        ways["对话模板"] = lambda r: ask_letter(lm, chat_prompt(lm, r),
                                                LETTERS)
    acc = {}
    for way, ask in ways.items():
        acc[way] = sum(ask(r) == r["answer"] for r in items) / len(items)
        print(f"  {lm.name:<14}{way}{' ' * (14 - width(way))}"
              f"{acc[way]:6.1%}", flush=True)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    items, shots = load(args.n, args.seed)
    n_subj = len({r["subject"] for r in items})
    se = math.sqrt(0.25 / len(items))
    print(f"MMLU测试集随机抽{len(items)}道题（{n_subj}个科目），随机猜是25%，"
          f"标准误差最大{se:.1%}")
    table = {}
    for path in args.models:
        lm = LM(path, args.device)
        table[lm.name] = evaluate(lm, items, shots)
    ways = list(dict.fromkeys(w for acc in table.values() for w in acc))
    print("\n" + " " * 16 + "".join(rjust(w, 14) for w in ways))
    for name, acc in table.items():
        cells = "".join(f"{acc[w]:>14.1%}" if w in acc else " " * 14
                        for w in ways)
        print(f"{name:<16}{cells}")


if __name__ == "__main__":
    main()
