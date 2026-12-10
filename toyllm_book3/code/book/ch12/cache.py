"""第十二章：前缀缓存的探针。

四件事各做一次，看服务端报的缓存命中词元怎么变：
    重复   一模一样再发一次
    追加   在末尾多问一句
    改中间 把中间那一段换掉
    改开头 把系统提示词的第一句换掉

每次请求都很大、回答都只有一个字，这样词元几乎全在输入上，看得清。
结果写进 data/cache.json 和 data/cache.txt。
"""
import json
import os
import time

import agent

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")

LINES = 620


def filler(tag):
    """一段看起来像文件内容的填充物，行号、代码、注释都有，别让模型真去读它。"""
    out = []
    for i in range(1, LINES + 1):
        if i % 7 == 0:
            out.append(f"{i}\tdef helper_{i}(xs):")
        elif i % 7 == 1:
            out.append(f"{i}\t    # step {i}: keep the accumulator in sync with the caller")
        elif i % 7 == 2:
            out.append(f"{i}\t    total = sum(xs) + {i} * len(xs)")
        elif i % 7 == 3:
            out.append(f"{i}\t    return total if xs else None")
        elif i % 7 == 4:
            out.append(f"{i}\t    # {tag} branch {i}, do not touch unless the caller asks")
        else:
            out.append(f"{i}\t    pass")
    return "\n".join(out)


def probe(label, messages, note):
    t0 = time.monotonic()
    data = agent.turn(messages, max_tokens=8)
    seconds = round(time.monotonic() - t0, 2)
    u = data.get("usage") or {}
    hit = u.get("prompt_cache_hit_tokens", 0)
    prompt = u.get("prompt_tokens", 0)
    return {"label": label, "note": note, "prompt": prompt, "hit": hit,
            "miss": u.get("prompt_cache_miss_tokens", prompt - hit),
            "seconds": seconds}


def main():
    os.makedirs(OUT, exist_ok=True)
    system = {"role": "system", "content": "You are a coding agent. Answer with one word."}
    body = filler("main")
    head = {"role": "user", "content": "下面是项目里的一个文件，先不用管它。\n" + body}
    ask = {"role": "user", "content": "只回复 OK。"}

    base = [system, head, ask]
    rows = []
    rows.append(probe("第一次", base, "没有任何缓存可命中"))
    rows.append(probe("重复", base, "与上一次一字不差"))
    rows.append(probe("追加", base + [{"role": "assistant", "content": "OK"},
                                    {"role": "user", "content": "再说一遍 OK。"}],
                      "在末尾多了一轮，前面没动"))
    changed = dict(head, content=head["content"].replace(
        "def helper_350(xs):", "def helper_350(xs, k=1):"))
    rows.append(probe("改中间", [system, changed, ask], "第 350 行动了一个字符"))
    new_sys = {"role": "system",
               "content": "You are a careful coding agent. Answer with one word."}
    rows.append(probe("改开头", [new_sys, head, ask], "系统提示词多了一个词"))
    rows.append(probe("再重复", [new_sys, head, ask], "与上一次一字不差"))

    for r in rows:
        print(f"{r['label']:<6} 输入 {r['prompt']:>6}，命中 {r['hit']:>6}，"
              f"未命中 {r['miss']:>6}，{r['seconds']}s", flush=True)
    json.dump(rows, open(os.path.join(OUT, "cache.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    lines = [f"模型 {agent.MODEL}，同一段 {LINES} 行的填充内容，每次只回一个字", ""]
    for r in rows:
        lines.append(f"{r['label']:<6} {r['note']}")
        lines.append(f"       输入 {r['prompt']:>6}，命中 {r['hit']:>6}，"
                     f"未命中 {r['miss']:>6}，用时 {r['seconds']}s")
    open(os.path.join(OUT, "cache.txt"), "w", encoding="utf-8").write("\n".join(lines))
    print("wrote data/cache.json 和 data/cache.txt")


if __name__ == "__main__":
    main()
