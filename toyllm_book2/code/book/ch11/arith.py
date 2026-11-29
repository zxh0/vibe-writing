"""第十一章 · 加法题和减法题：出题、标准回答、判分

第九章的addition.py，多了减法。加法题是“What is 345 + 678?”，标准回答是
“345 + 678 = 1023”；减法题是“What is 678 - 345?”，标准回答是
“678 - 345 = 333”。减法题让大数在前，答案不会是负数。

两种题一模一样的格式，只差一个符号，正好拿来训两个LoRA：同一个模型，
挂上一个会加，挂上另一个会减。

运行（出几道题，给几个回答判分）：
    cd code
    uv run python book/ch11/arith.py
"""

import random
import re

OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b}


def make(rng, da, db, op="+"):
    """出一道题：两个数分别是da位、db位。1位数包括0。减法题大数在前。"""
    def number(d):
        return rng.randint(0 if d == 1 else 10 ** (d - 1), 10 ** d - 1)
    a, b = number(da), number(db)
    if op == "-" and a < b:
        a, b = b, a
    return a, b


def question(a, b, op="+"):
    return f"What is {a} {op} {b}?"


def solution(a, b, op="+"):
    """标准回答，SFT用。"""
    return f"{a} {op} {b} = {OPS[op](a, b)}"


def reward(text, a, b, stopped, op="+"):
    """1：自己停下，而且最后一个数是正确答案；否则0。"""
    numbers = re.findall(r"\d+", text)
    return float(stopped and bool(numbers)
                 and int(numbers[-1]) == OPS[op](a, b))


def main():
    rng = random.Random(0)
    for op in OPS:
        for da, db in [(1, 1), (2, 2), (3, 3), (4, 2)]:
            a, b = make(rng, da, db, op)
            print(f"{da}位 {op} {db}位  {question(a, b, op):<24}"
                  f"{solution(a, b, op)}")
        print()
    a, b = 678, 345
    for text, op in [("678 - 345 = 333", "-"), ("678 - 345 = 1023", "-"),
                     ("678 + 345 = 1023", "+"), ("678 + 345 = 333", "+")]:
        print(f"  奖励 {reward(text, a, b, True, op):.0f}  {op}  {text}")


if __name__ == "__main__":
    main()
