"""第十二章：一个长任务，不整理上下文，让它一直长。

任务分五段，一段一个函数，记录每一轮的输入词元、缓存命中、用时和累计花费。
数据的用途是那张增长曲线：第 N 轮要重发前 N-1 轮的全部内容。
"""
import json
import os

import agent
import bench

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")

TASK = """给 stats.py 加五个函数，一次做一个，做完了再下一个：
1. mode(xs)：众数，出现次数最多的值；并列时取最小的。
2. range_(xs)：最大值减最小值。
3. zscore(xs)：标准化，(x - 均值) / 标准差；标准差是 0 时返回全 None。
4. quantile(xs, p)：分位数，p 在 [0, 1] 之间，用线性插值。
5. clamp(xs, lo, hi)：把每个值夹到 [lo, hi] 之间。

每个函数都按项目约定办：写进 stats.py、测试加到 tests/、在 docs/api.md 登记一行、
跑 make check 通过。五个都做完再交卷。"""


def main():
    os.makedirs(OUT, exist_ok=True)
    cwd = bench.fresh_ws("grow")
    print("跑一个五段的长任务，策略 none", flush=True)
    rec = agent.run(TASK, cwd, policy="none", max_rounds=34, quiet=True)
    funcs = ["mode", "range_", "zscore", "quantile", "clamp"]
    g = bench.grade(cwd, funcs)
    rec.update({k: v for k, v in g.items() if k != "check_out"})
    rec["funcs_done"] = sum(1 for f in funcs if g["funcs"].get(f))
    print(f"轮数 {rec['rounds']}，五个函数做到 {rec['funcs_done']} 个，"
          f"检查 {rec['check_pass']}，峰值 {rec['peak_prompt']} 词元，${rec['cost']}")

    json.dump(rec, open(os.path.join(OUT, "grow.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    lines = [f"模型 {agent.MODEL}，策略 none，最多 34 轮，任务分五段",
             f"做到 {rec['funcs_done']}/5，检查 {rec['check_pass']}，"
             f"总花费 ${rec['cost']}，用时 {rec['elapsed']}s", ""]
    total = 0
    for r in rec["per_round"]:
        total += r["prompt"]
        lines.append(f"第 {r['round']:>2} 轮 输入 {r['prompt']:>6} "
                     f"(命中 {r['hit']:>6} / 未命中 {r['miss']:>6}) "
                     f"输出 {r['completion']:>4} 用时 {r['seconds']:>5}s "
                     f"累计输入 {total}")
    open(os.path.join(OUT, "grow.txt"), "w", encoding="utf-8").write("\n".join(lines))
    print("wrote data/grow.json 和 data/grow.txt")


if __name__ == "__main__":
    main()
