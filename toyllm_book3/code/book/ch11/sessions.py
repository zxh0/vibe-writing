"""第十一章：会话的保存和恢复。

两件事。
一、中断以后直接用原文重发，会被服务端拒掉。这里造一份“工具调用没拿到结果”的
   历史，把原始报错抄下来，再补上结果重发一次，看它还认不认。
二、同一段任务，中断之后接着跑，和换个进程从头问，差多少。两组都在同一份工作区
   快照上跑，判分都是`make check`加一句`stats.mode([])`。

用法：python3 sessions.py
输出：data/sessions.txt（同一次运行的完整记录）、data/resume.json
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error

import agent

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.join(HERE, "workspace")
DATA = os.path.join(HERE, "data")
REPEATS = 2

PHASE1 = ("读一下 stats.py 和 tests/test_stats.py，然后用一句话告诉我：这个工程加一个"
          "新函数时，测试该放哪、检查该跑什么命令。不要改文件。")
PHASE2 = "好，按你说的给 stats.py 加一个 mode 函数：出现次数最多的元素，并列时取较小的那个。"


def fresh_ws(prefix="ch11-sess-"):
    d = tempfile.mkdtemp(prefix=prefix)
    for name in os.listdir(WS):
        src, dst = os.path.join(WS, name), os.path.join(d, name)
        shutil.copytree(src, dst) if os.path.isdir(src) else shutil.copy(src, dst)
    subprocess.run(["git", "init", "-q"], cwd=d)
    subprocess.run(["git", "add", "-A"], cwd=d)
    subprocess.run(["git", "-c", "user.email=a@b", "-c", "user.name=a",
                    "commit", "-qm", "init"], cwd=d)
    return d


def grade(cwd):
    p = subprocess.run(["make", "check"], cwd=cwd, capture_output=True, text=True)
    probe = subprocess.run([sys.executable, "-c", "import stats;print(repr(stats.mode([])))"],
                           cwd=cwd, capture_output=True, text=True)
    has_test = any("mode" in open(os.path.join(cwd, "tests", f), encoding="utf-8").read()
                   for f in os.listdir(os.path.join(cwd, "tests")) if f.endswith(".py"))
    return {"check_pass": p.returncode == 0, "empty": probe.stdout.strip() or probe.stderr.strip()[:60],
            "test_added": has_test}


def dangling():
    """中断在工具调用中间：原样发、补一条结果、再从日志重建，三种各发一次。"""
    out = []
    msgs = [{"role": "system", "content": agent.system_prompt(WS, True)},
            {"role": "user", "content": "看一眼 stats.py，然后告诉我这个项目怎么跑检查。"}]
    msg = agent.turn(msgs)["choices"][0]["message"]
    if not msg.get("tool_calls"):
        return "这一次它没调工具，重跑 sessions.py。"
    hist = msgs + [msg]                     # 工具结果没写回，中断就在这里

    def why(call):
        try:
            call(hist)
            return "没有报错？"
        except urllib.error.HTTPError as e:
            return f"HTTP {e.code} " + json.loads(e.read())["error"]["message"].split("(request_id")[0].strip()

    out.append("A. 原样重发（assistant 说要调工具，结果没写回）")
    out.append("   " + why(agent.turn))

    fixed, added = agent.Session.repair([dict(m) for m in hist])
    out.append(f"B. 补 {added} 条 error 结果再发")
    done = agent.turn(fixed)["choices"][0]["message"]
    out.append("   " + ((done.get("content") or "(又调了一次工具)")[:100].replace("\n", " ")))

    ids = [f"call_{i}" for i in range(len(msg["tool_calls"]))]
    rebuilt = msgs + [{"role": "assistant", "content": "",
                       "tool_calls": [dict(c, id=i) for c, i in zip(msg["tool_calls"], ids)]},
                      *[{"role": "tool", "tool_call_id": i, "content": "exit 0"} for i in ids]]
    out.append("C. 从日志重建历史（id 自己编，没存 reasoning_content）")
    out.append("   " + why(lambda m: agent.turn(rebuilt)))
    return "\n".join(out)


def main():
    os.makedirs(DATA, exist_ok=True)
    lines = ["===== 一、中断在工具调用中间 =====", dangling(), ""]
    rows = []
    for rep in range(1, REPEATS + 1):
        cwd = fresh_ws(f"ch11-resume-{rep}-")
        session = agent.Session(os.path.join(DATA, f"session-{rep}.jsonl"))
        if os.path.exists(session.path):
            os.remove(session.path)
        lines.append(f"===== 第{rep}遍：第一阶段，只读，跑到第二轮强行停 =====")
        rec1 = agent.run(PHASE1, cwd, session=session, max_rounds=2)
        lines.append(f"-- 停下时 {rec1['rounds']} 轮，词元 {rec1['tokens']['prompt']}"
                     f"+{rec1['tokens']['completion']}，会话存了 "
                     f"{sum(1 for _ in open(session.path))} 行")
        snap_a = shutil.copytree(cwd, cwd + "-a")
        snap_b = shutil.copytree(cwd, cwd + "-b")

        lines.append(f"===== 第{rep}遍：接着跑（读回会话）=====")
        ra = agent.run(PHASE2, snap_a, session=session, resume=session.path)
        ra.update(grade(snap_a))
        ra.update({"name": "resume", "rep": rep})
        rows.append(ra)
        ra["reads"] = sum(1 for c in ra["calls"] if c["name"] == "read_file")
        lines.append(f"-- 轮数 {ra['rounds']}，read_file {ra['reads']}，"
                     f"输入词元 {ra['tokens']['prompt']}，过关 {ra['check_pass']}，"
                     f"mode([])={ra['empty']}")

        lines.append(f"===== 第{rep}遍：换个进程从头问（只有项目记忆，没有会话）=====")
        rb = agent.run(PHASE2, snap_b)
        rb.update(grade(snap_b))
        rb.update({"name": "fresh", "rep": rep})
        rows.append(rb)
        rb["reads"] = sum(1 for c in rb["calls"] if c["name"] == "read_file")
        lines.append(f"-- 轮数 {rb['rounds']}，read_file {rb['reads']}，"
                     f"输入词元 {rb['tokens']['prompt']}，过关 {rb['check_pass']}，"
                     f"mode([])={rb['empty']}")

        for d in (cwd, snap_a, snap_b):
            shutil.rmtree(d, ignore_errors=True)

    for r in rows:
        r.pop("messages", None)
    json.dump(rows, open(os.path.join(DATA, "resume.json"), "w"), ensure_ascii=False, indent=1)
    open(os.path.join(DATA, "sessions.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote data/sessions.txt, data/resume.json")


if __name__ == "__main__":
    main()
