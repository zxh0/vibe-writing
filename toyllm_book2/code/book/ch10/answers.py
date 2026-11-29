"""第十章 · 两份回答长什么样

    1. 挑一个问题，把老师的回答和原来的回答并排打印出来。
    2. 数一数格式：两份训练集里，带加粗（**）、小标题（###）、
       LaTeX（$）、分隔线（---）、表情符号的回答各占多少。只数老师那份
       留下来的问题，两边的问题一样。

运行（几秒钟）：
    cd code
    uv run python book/ch10/answers.py val-18
"""

import argparse
import json
import re
import textwrap

from config import DATA

MARKS = [("加粗 **", lambda s: "**" in s),
         ("小标题 ###", lambda s: re.search(r"^#{2,4} ", s, re.M) is not None),
         ("LaTeX $", lambda s: "$" in s and re.search(r"\$[^$\n]*[\\^_]", s)
          is not None),
         ("分隔线 ---", lambda s: re.search(r"^---+$", s, re.M) is not None),
         ("表情符号", lambda s: re.search("[\U0001F300-\U0001FAFF✅]", s)
          is not None)]


def width(s):
    return sum(2 if ord(c) > 0x2e80 else 1 for c in s)


def show(label, text):
    print(f"[{label}]")
    for line in text.splitlines():
        print(textwrap.fill(line, 76, initial_indent="  ",
                            subsequent_indent="  ") or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id", nargs="?", default="val-18", help="问题的id")
    args = ap.parse_args()
    prompts = {}
    for line in (DATA / "distill" / "prompts.jsonl").open():
        p = json.loads(line)
        prompts[p["id"]] = p
    teacher = {}
    for line in (DATA / "distill" / "teacher.jsonl").open():
        t = json.loads(line)
        teacher[t["id"]] = t

    p = prompts[args.id]
    print(textwrap.fill(p["prompt"], 74, initial_indent="问：",
                        subsequent_indent="    ") + "\n")
    show("老师", teacher[args.id]["answer"])
    print()
    show("原来", p["orig"])

    # 和prepare_distill.py留下的大致相同：老师写完了的训练集问题。
    kept = [i for i, t in teacher.items()
            if t["finished"] and prompts[i]["split"] == "train"]
    print(f"\n训练集里老师写完了的{len(kept):,}个问题，带这些格式的回答占多少：")
    print("  格式" + " " * 10 + "老师" + " " * 4 + "原来")
    for name, has in MARKS:
        a = sum(has(teacher[i]["answer"]) for i in kept) / len(kept)
        b = sum(has(prompts[i]["orig"]) for i in kept) / len(kept)
        print(f"  {name}{' ' * (12 - width(name))}{a:>6.1%}{b:>8.1%}")


if __name__ == "__main__":
    main()
