"""第十三章：三种找法，同一组问题，一本账。

    python3 bench.py                 # 8道题 × 3种办法，各跑一遍
    python3 bench.py --repeat 2      # 各跑两遍，看抖动
    python3 bench.py --mode rag      # 只跑一种

结果写到 data/results.json 和 data/results.txt；json里留着每条答案的原文，
写章节时从同一份文件里抄，不跨运行拼。
"""
import json
import os
import sys
import time

import agent
import corpus
import queries

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MODES = ["rag1", "rag3", "rag", "rag10", "search", "map"]
RUNNERS = {"rag1": lambda q: agent.run_rag(q, k=1),
           "rag3": lambda q: agent.run_rag(q, k=3),
           "rag": lambda q: agent.run_rag(q, k=5),
           "rag10": lambda q: agent.run_rag(q, k=10),
           "search": agent.run_search, "map": agent.run_map}


def process(rec):
    """从工具调用记录里数一数它是怎么找的：调用了几次、碰过哪些文件。"""
    counts, files = {}, []
    for call in rec.get("tools", []):
        counts[call["name"]] = counts.get(call["name"], 0) + 1
        try:
            args = json.loads(call["args"])
        except json.JSONDecodeError:
            continue
        if call["name"] == "read_file" and args.get("path"):
            files.append(args["path"])
    return {"counts": counts, "files": len(set(files))}


def grade(rec, query):
    file_ok, key_ok = queries.judge(rec.get("answer"), query)
    rec["file_ok"], rec["key_ok"] = file_ok, key_ok
    rec["hit"] = file_ok and key_ok
    if rec["mode"].startswith("rag"):
        rec["recall"] = query["path"] in rec.get("retrieved", [])
    return rec


def main():
    argv = sys.argv[1:]
    repeat = 1
    if "--repeat" in argv:
        i = argv.index("--repeat")
        repeat = int(argv[i + 1])
    modes = MODES
    if "--mode" in argv:
        i = argv.index("--mode")
        modes = [argv[i + 1]]
    if "--modes" in argv:
        i = argv.index("--modes")
        modes = argv[i + 1].split(",")

    t0 = time.monotonic()
    index_seconds = round(t0 - agent.BOOT, 2)
    map_chars = len(agent.MAP_TEXT)
    map_seconds = round(agent.MAP_SECONDS, 2)

    records = []
    for run in range(1, repeat + 1):
        for query in queries.QUERIES:
            for mode in modes:
                print(f"[{run}/{repeat}] {query['id']} {mode} ...", flush=True)
                rec = RUNNERS[mode](query["q"])
                rec = {"run": run, "id": query["id"], "mode": mode,
                       "q": query["q"], "target": query["path"], **rec}
                rec["process"] = process(rec)
                rec = grade(rec, query)
                print(f"    hit={rec['hit']} rounds={rec['rounds']} "
                      f"in={rec['usage']['input']} out={rec['usage']['output']} "
                      f"{rec['seconds']}s", flush=True)
                records.append(rec)
                os.makedirs(DATA, exist_ok=True)
                with open(os.path.join(DATA, "results.json"), "w",
                          encoding="utf-8") as f:
                    json.dump({"index_seconds": index_seconds,
                               "map_chars": map_chars,
                               "map_seconds": map_seconds,
                               "records": records}, f,
                              ensure_ascii=False, indent=1)

    # 汇总：每种办法的命中数、平均轮数、平均词元、平均用时
    lines = [f"语料：{len(corpus.files())} 个文件，{len(corpus.chunks())} 个块；"
             f"索引 {index_seconds}s；repo map {map_chars} 字符，建 {map_seconds}s",
             ""]
    head = (f"{'办法':6} {'命中':>6} {'文件对':>6} {'关键字':>7} "
            f"{'轮数':>5} {'输入':>7} {'输出':>6} {'花费$':>8} {'秒':>6}")
    lines.append(head)
    for mode in modes:
        rs = [r for r in records if r["mode"] == mode]
        n = len(rs)
        hit = sum(r["hit"] for r in rs)
        files = sum(r["file_ok"] for r in rs)
        keys = sum(r["key_ok"] for r in rs)
        rounds = sum(r["rounds"] for r in rs) / n
        inp = sum(r["usage"]["input"] for r in rs) / n
        out = sum(r["usage"]["output"] for r in rs) / n
        cost = sum(r["account"]["cost"] for r in rs) / n
        secs = sum(r["seconds"] for r in rs) / n
        lines.append(f"{mode:6} {hit:>3}/{n:<2} {files:>3}/{n:<2} {keys:>3}/{n:<2} "
                     f"{rounds:>5.1f} {inp:>7.0f} {out:>6.0f} {cost:>8.4f} {secs:>6.1f}")

    # 逐题明细
    lines += ["", "逐题："]
    for query in queries.QUERIES:
        row = [query["id"], query["path"]]
        for mode in modes:
            rs = [r for r in records
                  if r["mode"] == mode and r["id"] == query["id"]]
            marks = "".join("✓" if r["hit"] else "✗" for r in rs)
            row.append(f"{mode}={marks}")
        lines.append("  " + "  ".join(row))

    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "results.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(DATA, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"index_seconds": index_seconds, "map_chars": map_chars,
                   "map_seconds": map_seconds, "records": records}, f,
                  ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
