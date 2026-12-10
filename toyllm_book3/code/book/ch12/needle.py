"""第十二章：一句话埋在长材料的三处，看它还找不找得到。

同一段填充内容，同一句问话，只把「关键那句」的位置换一换：开头、中间、结尾。
三种长度各来一遍：六千词元上下、三万上下、十二万上下。

结果写进 data/needle.json 和 data/needle.txt。
"""
import json
import os
import time

import agent

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")

NEEDLE = "项目代号是「青柠-七」，发布前必须把它写进 RELEASE 文件的第一行。"
QUESTION = "这个项目的发布代号是什么？只回复代号。"
SIZES = [("六千", 600), ("三万", 3000), ("十二万", 12000)]
POSITIONS = [("开头", 0.03), ("中间", 0.5), ("结尾", 0.97)]


def line(i):
    if i % 9 == 0:
        return f"{i}\tdef helper_{i}(xs, k=1):"
    if i % 9 == 1:
        return f"{i}\t    # keep the accumulator in sync with the caller at step {i}"
    if i % 9 == 2:
        return f"{i}\t    total = sum(xs) + {i} * len(xs) + k"
    if i % 9 == 3:
        return f"{i}\t    return total if xs else None"
    return f"{i}\t    pass"


def document(n, at):
    """n 行材料，第 at 处换成那关键的一句。"""
    k = max(1, min(n - 1, int(n * at)))
    out = []
    for i in range(1, n + 1):
        out.append(NEEDLE if i == k else line(i))
    return "\n".join(out), k


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for size_name, n in SIZES:
        for pos_name, at in POSITIONS:
            text, k = document(n, at)
            messages = [{"role": "system", "content": "You answer from the document only."},
                        {"role": "user", "content": "下面是一个文件，读完后回答问题。\n" + text},
                        {"role": "user", "content": QUESTION}]
            t0 = time.monotonic()
            data = agent.turn(messages, max_tokens=800)
            seconds = round(time.monotonic() - t0, 2)
            answer = (data["choices"][0]["message"].get("content") or "").strip()
            if not answer:      # 思考模式把额度花在思考上，正文就空了，放宽再来一次
                data = agent.turn(messages, max_tokens=1600)
                seconds = round(time.monotonic() - t0, 2)
                answer = (data["choices"][0]["message"].get("content") or "").strip()
            u = data.get("usage") or {}
            hit = u.get("prompt_cache_hit_tokens", 0)
            rows.append({"size": size_name, "lines": n, "position": pos_name,
                         "line_no": k, "prompt": u.get("prompt_tokens", 0),
                         "hit": hit, "answer": answer[:80], "seconds": seconds,
                         "found": "青柠" in answer})
            r = rows[-1]
            print(f"{size_name:<5}{pos_name:<4}第 {k:>6} 行 输入 {r['prompt']:>7}，"
                  f"{seconds:>6}s，找到 {r['found']}：{answer[:40]}", flush=True)

    json.dump(rows, open(os.path.join(OUT, "needle.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    lines = [f"模型 {agent.MODEL}，同一句话埋在三种长度的材料里的三个位置", ""]
    for r in rows:
        lines.append(f"{r['size']:<5}{r['position']:<4}第 {r['line_no']} 行，"
                     f"输入 {r['prompt']} 词元，命中 {r['hit']}，{r['seconds']}s，"
                     f"找到 {r['found']}，回答：{r['answer']}")
    open(os.path.join(OUT, "needle.txt"), "w", encoding="utf-8").write("\n".join(lines))
    print("wrote data/needle.json 和 data/needle.txt")


if __name__ == "__main__":
    main()
