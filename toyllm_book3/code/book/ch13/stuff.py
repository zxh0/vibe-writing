"""第十三章：把整个语料塞进一次请求，作为「检索」的对照。

不是三种找法之一，是它们要解决的问题本身：如果全塞得下、又付得起，
还需要找吗？八道题各问一次，看它答得怎么样、一次要多少词元。

    python3 stuff.py
"""
import json
import os
import time

import agent
import corpus
import queries

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def dump():
    """整份语料摊成一段文本，每个文件前面加一行路径。"""
    parts = []
    for rel in corpus.files():
        with open(os.path.join(corpus.ROOT, rel), encoding="utf-8") as f:
            parts.append(f"### {rel}\n{f.read()}")
    return "\n\n".join(parts)


def main():
    body = dump()
    system = (
        "Answer questions about the Python codebase below. The whole codebase is "
        "included. Name the file as chNN/file.py, quote the key line, and give the "
        "line number if you can. If the answer is not here, say NOT FOUND.\n\n"
        + body)
    records = []
    for q in queries.QUERIES:
        print(q["id"], "asking ...", flush=True)
        t0 = time.monotonic()
        state = {"usage": {"input": 0, "hit": 0, "miss": 0, "output": 0}}
        data = agent.one_shot(system, q["q"], state=state)
        seconds = round(time.monotonic() - t0, 2)
        choice = data["choices"][0]
        answer = (choice["message"].get("content") or "").strip()
        file_ok, key_ok = queries.judge(answer, q)
        rec = {"id": q["id"], "q": q["q"], "target": q["path"],
               "answer": answer, "usage": state["usage"],
               "account": agent.account(state), "finish": choice.get("finish_reason"),
               "file_ok": file_ok, "key_ok": key_ok,
               "hit": file_ok and key_ok, "seconds": seconds}
        records.append(rec)
        print(f"  hit={rec['hit']} in={state['usage']['input']} "
              f"out={state['usage']['output']}", flush=True)
        os.makedirs(DATA, exist_ok=True)
        with open(os.path.join(DATA, "stuff.json"), "w", encoding="utf-8") as f:
            json.dump({"chars": len(body), "records": records}, f,
                      ensure_ascii=False, indent=1)

    n = len(records)
    lines = [
        f"整份语料 {len(corpus.files())} 个文件，{len(body)} 字符",
        f"第一次请求 prompt_tokens = {records[0]['usage']['input']}",
        "",
        f"{'题目':4} {'命中':4} {'输入':>7} {'命中词元':>8} {'未命中':>7} {'输出':>6}",
    ]
    for r in records:
        u = r["usage"]
        lines.append(f"{r['id']:4} {'是' if r['hit'] else '否':4} "
                     f"{u['input']:>7} {u['hit']:>8} {u['miss']:>7} {u['output']:>6}")
    lines.append("")
    lines.append(f"命中 {sum(r['hit'] for r in records)}/{n}；"
                 f"平均输入 {sum(r['usage']['input'] for r in records) / n:.0f}，"
                 f"平均输出 {sum(r['usage']['output'] for r in records) / n:.0f}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(DATA, "stuff.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
