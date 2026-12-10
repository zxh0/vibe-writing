"""第十二章：同一件活儿，四种上下文策略各跑两遍。

任务是一次加三个函数，规矩都在项目记忆里。三种策略只在「怎么整理历史」
上不同，别的都一样：同一个系统提示词、同一套工具、同一份工作区。

输出 data/results.json（给 plots.py）和 data/results.txt（同一次运行的完整记录）。
"""
import json
import os
import shutil
import subprocess
import tempfile

import agent

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.join(HERE, "workspace")
OUT = os.path.join(HERE, "data")

TASK = """给 stats.py 加三个函数，一次做一个，做完了再下一个：
1. mode(xs)：众数，出现次数最多的值；并列时取最小的那个。
2. range_(xs)：最大值减最小值。
3. zscore(xs)：标准化，(x - 均值) / 标准差；标准差是 0 时返回全 None。

每个函数都按项目约定办：写进 stats.py、测试加到 tests/、在 docs/api.md 登记一行、
跑 make check 通过。三个都做完再交卷。"""

POLICIES = ["none", "crop", "compact", "compact+note"]
REPS = 2
WINDOW = 4000
MAX_ROUNDS = 24


def fresh_ws(tag):
    d = tempfile.mkdtemp(prefix=f"ws12-{tag}-")
    for name in os.listdir(WS):
        src = os.path.join(WS, name)
        dst = os.path.join(d, name)
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy(src, dst)
    for cmd in (["git", "init", "-q", "."],
                ["git", "add", "-A"],
                ["git", "-c", "user.email=a@b", "-c", "user.name=a", "commit", "-qm", "init"]):
        subprocess.run(cmd, cwd=d, capture_output=True)
    return d


def grade(cwd, names=("mode", "range_", "zscore")):
    src = open(os.path.join(cwd, "stats.py"), encoding="utf-8").read()
    funcs = {n: f"def {n}(" in src for n in names}
    tests_dir = os.path.join(cwd, "tests")
    tests = "".join(open(os.path.join(tests_dir, f), encoding="utf-8").read()
                    for f in sorted(os.listdir(tests_dir)) if f.endswith(".py"))
    docs = open(os.path.join(cwd, "docs", "api.md"), encoding="utf-8").read()
    check = subprocess.run(["make", "check"], cwd=cwd, capture_output=True, text=True)
    return {"funcs": funcs, "all_funcs": all(funcs.values()),
            "tests_cover": all(n in tests for n in names),
            "docs_ok": all(n in docs for n in names),
            "check_pass": check.returncode == 0,
            "check_out": (check.stdout + check.stderr).strip()[-300:]}


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, lines = [], []
    lines.append(f"模型 {agent.MODEL}，阈值 {WINDOW} 词元，每种策略 {REPS} 遍，"
                 f"最多 {MAX_ROUNDS} 轮")
    lines.append("")
    for policy in POLICIES:
        for rep in range(1, REPS + 1):
            cwd = fresh_ws(f"{policy}-{rep}")
            print(f"== {policy} 第 {rep} 遍 ==", flush=True)
            log = []
            rec = agent.run(TASK, cwd, policy=policy, window=WINDOW,
                            max_rounds=MAX_ROUNDS, quiet=True)
            g = grade(cwd)
            rec.update({k: v for k, v in g.items() if k != "check_out"})
            rec["rep"] = rep
            rec["workspace"] = cwd
            rows.append(rec)

            head = (f"{policy:<12}{rep:<3}{rec['rounds']:<5}"
                    f"{str(rec['all_funcs']):<9}{str(rec['check_pass']):<7}"
                    f"{str(rec['docs_ok']):<7}{str(rec['tests_cover']):<7}"
                    f"{rec['peak_prompt']:<8}{rec['usage']['hit']:<9}"
                    f"{rec['usage']['miss']:<9}{rec['cost']:<8}")
            print(head, flush=True)
            lines.append(head)
            lines.append(f"  压缩 {sum(1 for e in rec['events'] if e['action'] == 'compact')} 次，"
                         f"裁剪 {sum(1 for e in rec['events'] if e['action'] == 'crop')} 处，"
                         f"轮数 {rec['rounds']}，用时 {rec['elapsed']}s，"
                         f"结尾历史 {rec['messages']} 条")
            for e in rec["events"]:
                lines.append("  " + json.dumps(e, ensure_ascii=False))
            for r in rec["per_round"]:
                lines.append(f"  第 {r['round']:>2} 轮 输入 {r['prompt']:>6} "
                             f"(命中 {r['hit']:>6} / 未命中 {r['miss']:>6}) "
                             f"输出 {r['completion']:>4} 用时 {r['seconds']}s")
            if not g["check_pass"]:
                lines.append("  检查输出：" + g["check_out"].replace("\n", " | ")[-300:])
            if rec["note"]:
                lines.append("  最后的计划：" + rec["note"].replace("\n", " | ")[:400])
            lines.append("")
            print(f"  -> 函数 {rec['all_funcs']}，检查 {rec['check_pass']}，"
                  f"峰值 {rec['peak_prompt']} 词元，${rec['cost']}", flush=True)

    json.dump(rows, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    open(os.path.join(OUT, "results.txt"), "w", encoding="utf-8").write("\n".join(lines))
    print("wrote data/results.json 和 data/results.txt")


if __name__ == "__main__":
    main()
