"""第十二章：笔记挂在哪，缓存差多少。

同一种压缩策略，只换笔记的位置：
    compact+note    笔记每轮临时挂在末尾，不进历史
    compact+append  笔记追加进历史，位置固定

两种各跑两遍，记录每一轮缓存命中和未命中。区别只在位置，别的一模一样。
结果写进 data/plan.json 和 data/plan.txt。
"""
import json
import os

import agent
import bench

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")

POLICIES = ["compact+note", "compact+append"]
REPS = 2


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, lines = [], []
    lines.append(f"模型 {agent.MODEL}，阈值 {bench.WINDOW} 词元，"
                 f"笔记两种挂法各 {REPS} 遍，最多 {bench.MAX_ROUNDS} 轮")
    lines.append("")
    for policy in POLICIES:
        for rep in range(1, REPS + 1):
            cwd = bench.fresh_ws(f"plan-{policy}-{rep}")
            print(f"== {policy} 第 {rep} 遍 ==", flush=True)
            rec = agent.run(bench.TASK, cwd, policy=policy, window=bench.WINDOW,
                            max_rounds=bench.MAX_ROUNDS, quiet=True)
            g = bench.grade(cwd)
            rec.update({k: v for k, v in g.items() if k != "check_out"})
            rec["rep"] = rep
            rows.append(rec)
            hit, miss = rec["usage"]["hit"], rec["usage"]["miss"]
            head = (f"{policy:<16}{rep:<3}{rec['rounds']:<5}"
                    f"{str(rec['all_funcs'] and rec['check_pass']):<7}"
                    f"{rec['peak_prompt']:<8}{hit:<9}{miss:<9}"
                    f"{hit / max(hit + miss, 1):<8.1%}{rec['cost']}")
            print(head, flush=True)
            lines.append(head)
            for r in rec["per_round"]:
                lines.append(f"  第 {r['round']:>2} 轮 输入 {r['prompt']:>6} "
                             f"(命中 {r['hit']:>6} / 未命中 {r['miss']:>6}) "
                             f"输出 {r['completion']:>4} 用时 {r['seconds']}s")
            for e in rec["events"]:
                lines.append("  " + json.dumps(e, ensure_ascii=False))
            lines.append("")

    json.dump(rows, open(os.path.join(OUT, "plan.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    open(os.path.join(OUT, "plan.txt"), "w", encoding="utf-8").write("\n".join(lines))
    print("wrote data/plan.json 和 data/plan.txt")


if __name__ == "__main__":
    main()
