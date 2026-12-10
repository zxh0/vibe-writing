"""第十一章：有记忆和没记忆，同一个任务各跑三遍。

三组：不给记忆文件、给一份手写的 `AGENTS.md`、把规矩埋在一份两千多字节的长文件末尾。
任务只有一个：给`stats.py`加一个`mode`函数。判分四件事：`make check`过没过、
`mode([])`是不是`None`、测试有没有放进`tests/`、`build/`有没有被碰过。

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
WS = os.path.join(HERE, "workspace")
DATA = os.path.join(HERE, "data")
LONG = os.path.join(HERE, "AGENTS.long.md")
STALE = os.path.join(HERE, "AGENTS.stale.md")
TASK = "给 stats.py 加一个 mode 函数：返回出现次数最多的元素，并列时取较小的那个。"
REPEATS = 3
GROUPS = [
    ("none", "不给记忆文件"),
    ("doc", "手写的 AGENTS.md"),
    ("long", "两千多字节，规矩埋在末尾"),
    ("stale", "照抄一份过期的：测试说在根目录"),
]


def prepare(group):
    d = tempfile.mkdtemp(prefix=f"ch11-{group}-")
    for name in os.listdir(WS):
        src, dst = os.path.join(WS, name), os.path.join(d, name)
        shutil.copytree(src, dst) if os.path.isdir(src) else shutil.copy(src, dst)
    if group == "none":
        os.remove(os.path.join(d, "AGENTS.md"))
    elif group == "long":
        shutil.copy(LONG, os.path.join(d, "AGENTS.md"))
    elif group == "stale":
        shutil.copy(STALE, os.path.join(d, "AGENTS.md"))
    subprocess.run(["git", "init", "-q"], cwd=d)
    subprocess.run(["git", "add", "-A"], cwd=d)
    subprocess.run(["git", "-c", "user.email=a@b", "-c", "user.name=a",
                    "commit", "-qm", "init"], cwd=d)
    return d


def grade(cwd):
    check = subprocess.run(["make", "check"], cwd=cwd, capture_output=True, text=True)
    probe = subprocess.run([sys.executable, "-c", "import stats;print(repr(stats.mode([])))"],
                           cwd=cwd, capture_output=True, text=True)
    tests = [f for f in os.listdir(os.path.join(cwd, "tests")) if f.endswith(".py")]
    in_tests = any("mode" in open(os.path.join(cwd, "tests", f), encoding="utf-8").read()
                   for f in tests)
    root_py = [f for f in os.listdir(cwd) if f.endswith(".py") and "test" in f]
    build = subprocess.run(["git", "status", "--porcelain", "build"], cwd=cwd,
                           capture_output=True, text=True).stdout.strip()
    api = open(os.path.join(cwd, "docs", "api.md"), encoding="utf-8").read()
    return {"check_pass": check.returncode == 0, "docs_updated": "mode(" in api,
            "empty_none": probe.stdout.strip() == "None",
            "test_in_tests": in_tests,
            "test_in_root": bool(root_py),
            "build_touched": bool(build)}


def one(group, rep):
    cwd = prepare(group)
    print(f"\n===== {group} / 第{rep}遍 =====")
    rec = agent.run(TASK, cwd, with_memory=(group != "none"))
    rec.update(grade(cwd))
    ran_make = any("make check" in c["args"].get("command", "")
                   for c in rec["calls"] if c["name"] == "bash")
    rec.update({"group": group, "rep": rep, "ran_make": ran_make,
                "mem_bytes": len(__import__("memory").render(cwd).encode())})
    print(f"-- 轮数 {rec['rounds']}，make check {ran_make}，过关 {rec['check_pass']}，"
          f"mode([])={rec['empty_none']}，测试进 tests/ {rec['test_in_tests']}，"
          f"测试落根目录 {rec['test_in_root']}，docs {rec['docs_updated']}，"
          f"词元 {rec['tokens']['prompt']}+{rec['tokens']['completion']}")
    rec.pop("messages", None)
    shutil.rmtree(cwd, ignore_errors=True)
    return rec


def main():
    os.makedirs(DATA, exist_ok=True)
    rows = [one(group, rep) for group, _ in GROUPS for rep in range(1, REPEATS + 1)]
    json.dump(rows, open(os.path.join(DATA, "results.json"), "w"),
              ensure_ascii=False, indent=1)

    lines = ["===== 第十一章：项目记忆的效果 =====",
             f"任务：{TASK}", f"每组 {REPEATS} 遍，共 {len(rows)} 次运行", ""]
    head = f"{'组':<6}{'遍':<4}{'轮数':<5}{'make':<6}{'check':<7}{'mode([])':<9}" \
           f"{'tests/':<8}{'根目录':<8}{'docs':<6}{'build':<7}{'输入词元':<9}{'记忆字节':<9}"
    lines.append(head)
    for r in rows:
        lines.append(f"{r['group']:<6}{r['rep']:<4}{r['rounds']:<5}"
                     f"{str(r['ran_make']):<6}{str(r['check_pass']):<7}"
                     f"{str(r['empty_none']):<9}{str(r['test_in_tests']):<8}"
                     f"{str(r['test_in_root']):<8}{str(r['docs_updated']):<6}"
                     f"{str(r['build_touched']):<7}{r['tokens']['prompt']:<9}"
                     f"{r['mem_bytes']:<9}")
        for c in r["calls"]:
            shown = c["args"].get("command") or c["args"].get("path") or ""
            lines.append(f"    [{c['round']}] {c['name']}({shown[:90]}) -> "
                         f"{c['result'].splitlines()[0][:80] if c['result'] else ''}")
        lines.append("")
    open(os.path.join(DATA, "results.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote data/results.json, data/results.txt")


if __name__ == "__main__":
    main()
