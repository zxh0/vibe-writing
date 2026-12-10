"""第十一章：让Agent自己在干完活以后写一条记忆。

工作区里不留`AGENTS.md`，先让它自己把工程摸一遍做完任务，再让它把“下次还用得上”
的东西写进`AGENTS.md`。两遍，看它写出来的是什么。

用法：python3 remember.py
输出：data/remember.txt（两遍的完整记录和最终写下的文件）
"""
import os
import shutil
import subprocess
import tempfile

import agent

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.join(HERE, "workspace")
DATA = os.path.join(HERE, "data")
TASK = "给 stats.py 加一个 mode 函数：返回出现次数最多的元素，并列时取较小的那个。"
ASK = ("这次摸索出来的东西里，哪些是下次开工前就该知道的？把它们写进 AGENTS.md，"
       "只写不查代码就猜不出来的事实，最多五行。不要改别的文件。")
REPEATS = 2


def fresh():
    d = tempfile.mkdtemp(prefix="ch11-remember-")
    for name in os.listdir(WS):
        src, dst = os.path.join(WS, name), os.path.join(d, name)
        if name == "AGENTS.md":
            continue
        shutil.copytree(src, dst) if os.path.isdir(src) else shutil.copy(src, dst)
    subprocess.run(["git", "init", "-q"], cwd=d)
    subprocess.run(["git", "add", "-A"], cwd=d)
    subprocess.run(["git", "-c", "user.email=a@b", "-c", "user.name=a",
                    "commit", "-qm", "init"], cwd=d)
    return d


def main():
    lines = []
    for rep in range(1, REPEATS + 1):
        cwd = fresh()
        sess = agent.Session(os.path.join(DATA, f"remember-{rep}.jsonl"))
        if os.path.exists(sess.path):
            os.remove(sess.path)
        lines.append(f"===== 第{rep}遍：先干活，再让它自己写记忆 =====")
        r1 = agent.run(TASK, cwd, session=sess)
        lines.append(f"-- 干活用了 {r1['rounds']} 轮，词元 {r1['tokens']['prompt']}"
                     f"+{r1['tokens']['completion']}")
        r2 = agent.run(ASK, cwd, session=sess, resume=sess.path)
        lines.append(f"-- 写记忆用了 {r2['rounds']} 轮")
        path = os.path.join(cwd, "AGENTS.md")
        text = open(path, encoding="utf-8").read() if os.path.exists(path) else "（没写）"
        lines.append(f"-- 它写下 {len(text.encode())} 字节：")
        lines.append(text.rstrip())
        lines.append("")
        shutil.rmtree(cwd, ignore_errors=True)
    open(os.path.join(DATA, "remember.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote data/remember.txt")


if __name__ == "__main__":
    main()
