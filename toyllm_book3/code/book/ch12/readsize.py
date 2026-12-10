"""第十二章：一次工具调用能吃掉多少上下文。

`read_file` 一次最多给两千行。造一份两千行的代码，原样发一次请求，
读服务端报的输入词元；再按每行的平均值推算更大的文件。

结果写进 data/readsize.txt。
"""
import json
import os

import agent

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")


def line(i):
    if i % 6 == 0:
        return f"def step_{i}(xs, k=1):"
    if i % 6 == 1:
        return f"    # keep the accumulator in sync with the caller at step {i}"
    if i % 6 == 2:
        return f"    total = sum(xs) + {i} * len(xs) + k"
    if i % 6 == 3:
        return f"    return total if xs else None"
    if i % 6 == 4:
        return f"    raise ValueError('step {i} got an empty list')"
    return "    pass"


def measure(n):
    text = "\n".join(line(i) for i in range(1, n + 1))
    data = agent.turn([{"role": "user", "content": text + "\n\n上面有多少行？只回复数字。"}],
                      max_tokens=800)
    u = data.get("usage") or {}
    return {"lines": n, "chars": len(text), "prompt": u.get("prompt_tokens", 0),
            "answer": (data["choices"][0]["message"].get("content") or "").strip()[:20]}


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = [measure(n) for n in (200, 2000)]
    per_line = rows[-1]["prompt"] / rows[-1]["lines"]
    lines = [f"模型 {agent.MODEL}", ""]
    for r in rows:
        lines.append(f"{r['lines']:>6} 行、{r['chars']:>7} 字符 -> {r['prompt']:>7} 词元"
                     f"（每行 {r['prompt'] / r['lines']:.1f}），模型回答「{r['answer']}」")
    lines.append("")
    for n in (10000, 100000):
        lines.append(f"按每行 {per_line:.1f} 词元推算：{n:,} 行的文件约 "
                     f"{int(n * per_line):,} 词元")
    text = "\n".join(lines)
    open(os.path.join(OUT, "readsize.txt"), "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
