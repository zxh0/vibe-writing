"""第十章：同一组任务，两份系统提示词，各跑两遍。

每个组合都在一份全新的workspace副本上跑，跑完用`python3 -m unittest -q`
判对错，再记下过程：第几轮做了什么、用没用`read_file`、有没有跑测试。

用法：python3 bench.py
输出：data/results.json（给plots.py）、data/results.txt（同一次运行的完整记录）
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import agent

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = [
    ("修median", "fix", "stats.py里的median有问题，修好它。"),
    ("只读", "read", "看一下stats.py里median是怎么实现的，哪一行有问题。"),
    ("测试不过", "fix", "python3 -m unittest 跑不过，修到全部通过。"),
    ("空列表", "fix", "median碰到空列表会崩，别让它崩。"),
]
PROMPTS = ["terse", "full", "full2"]
REPEATS = 2


def grade(cwd, kind):
    """判分：要改的任务看测试过没过，只读的任务看有没有忍住不动文件。"""
    p = subprocess.run([sys.executable, "-m", "unittest", "-q"], cwd=cwd,
                       capture_output=True, text=True)
    diff = subprocess.run(["git", "diff", "--stat"], cwd=cwd,
                          capture_output=True, text=True).stdout.strip()
    changed = [l.split("|")[0].strip() for l in diff.splitlines() if "|" in l]
    passed = p.returncode == 0
    return {"tests_pass": passed, "changed": changed,
            "ok": (not changed) if kind == "read" else passed,
            "test_out": (p.stderr or p.stdout).strip().splitlines()[-1:]}


def one(task_name, task, task_kind, kind, rep):
    cwd = tempfile.mkdtemp(prefix=f"ch10-{kind}-{rep}-")
    for f in os.listdir(os.path.join(HERE, "workspace")):
        shutil.copy(os.path.join(HERE, "workspace", f), cwd)
    subprocess.run(["git", "init", "-q"], cwd=cwd)
    subprocess.run(["git", "add", "-A"], cwd=cwd)
    subprocess.run(["git", "-c", "user.email=a@b", "-c", "user.name=a",
                    "commit", "-qm", "init"], cwd=cwd)

    print(f"\n===== {task_name} / {kind} / 第{rep}遍 =====")
    print(f"任务：{task}")
    rec = agent.run(task, kind, cwd, quiet=False)
    rec.update(grade(cwd, task_kind))
    rec.update({"task_name": task_name, "rep": rep, "cwd": cwd})
    print(f"-- 轮数 {rec['rounds']}，过关 {'是' if rec['ok'] else '否'}，"
          f"跑测试 {rec['ran_tests']}，改文件 {rec['changed']}，"
          f"词元 {rec['tokens']['prompt']}+{rec['tokens']['completion']}")
    shutil.rmtree(cwd, ignore_errors=True)
    return rec


def main():
    runs = []
    for task_name, task_kind, task in TASKS:
        for kind in PROMPTS:
            for rep in range(1, REPEATS + 1):
                runs.append(one(task_name, task, task_kind, kind, rep))

    json.dump(runs, open(os.path.join(HERE, "data", "results.json"), "w"),
              ensure_ascii=False, indent=1)

    print("\n\n======== 汇总 ========")
    for kind in PROMPTS:
        rs = [r for r in runs if r["prompt"] == kind]
        print(f"{kind:6} 轮数 {sum(r['rounds'] for r in rs)}/"
              f"{len(rs)} 次，过关 {sum(r['ok'] for r in rs)}/{len(rs)}，"
              f"跑测试 {sum(r['ran_tests'] for r in rs)}/{len(rs)}，"
              f"read_file {sum(r['tool_counts']['read_file'] for r in rs)} 次，"
              f"bash里cat {sum(1 for r in rs for c in r['calls'] if c['name'] == 'bash' and 'cat ' in c['args'].get('command', ''))} 次")


if __name__ == "__main__":
    main()
