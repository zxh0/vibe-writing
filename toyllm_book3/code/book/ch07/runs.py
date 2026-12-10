"""第七章：同一个任务，三套协议各跑一次，把完整日志落盘。

“代码效果”那张表的数字来自这个脚本，跑完写 data/runs.json 和 data/runs.txt。
每次都在 demo 的干净副本里跑，三个协议各用一个新副本，互不影响。

用法：
    set -a; . ../.env; set +a; python3 runs.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(HERE, "..", "ch06", "demo")
TASK = ("Run python3 test_stats.py in the current directory "
        "and fix the failing test.")
TOTAL = re.compile(
    r"\[total\] (\w+): (\d+) turns, input (\d+) \(cached (\d+)\), "
    r"output (\d+) \(thinking (\d+)\), cost ([\d.]+)")


def run(provider):
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "demo")
        shutil.copytree(DEMO, work)
        proc = subprocess.run(
            [sys.executable, os.path.join(HERE, "agent.py"),
             "--provider", provider, TASK],
            cwd=work, capture_output=True, text=True, timeout=600)
        log = proc.stdout + proc.stderr
        m = TOTAL.search(log)
        row = {"provider": provider, "log": log,
               "passed": "all tests passed" in log,
               "calls": log.count("[tool] ")}
        if m:
            row.update({"turns": int(m.group(2)), "input": int(m.group(3)),
                        "cached": int(m.group(4)), "output": int(m.group(5)),
                        "thinking": int(m.group(6)),
                        "cost": float(m.group(7))})
        return row


def main():
    rows = []
    for provider in ("chat", "messages", "responses"):
        row = run(provider)
        rows.append(row)
        print(f"{provider:9s} turns={row.get('turns')} calls={row['calls']} "
              f"input={row.get('input')} cached={row.get('cached')} "
              f"output={row.get('output')} thinking={row.get('thinking')} "
              f"cost={row.get('cost')} passed={row['passed']}")
    with open("data/runs.txt", "w") as f:
        for row in rows:
            f.write(f"===== {row['provider']} =====\n{row['log']}\n")
    json.dump([{k: v for k, v in row.items() if k != "log"} for row in rows],
              open("data/runs.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
