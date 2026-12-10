"""第十三章：只量检索这一步，不请模型。

    python3 retrieval.py

回答四个问题：语料切成了多少块、每块多大；建索引要多久；一次查询
在纯Python里要多少毫秒；把前k块摆出来，答案文件出现在第几块。
结果写到 data/retrieval.txt。
"""
import json
import os
import statistics
import time

import corpus
import queries

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
KS = [1, 3, 5, 10]


def main():
    fs = corpus.files()
    cs = corpus.chunks()
    sizes = sorted(len(p["text"]) for p in cs)
    lines = [
        f"文件 {len(fs)} 个，块 {len(cs)} 个，字符 {sum(sizes)} 个",
        f"每块字符：中位数 {statistics.median(sizes):.0f}，"
        f"最小 {sizes[0]}，最大 {sizes[-1]}，"
        f"平均 {sum(sizes) / len(sizes):.0f}",
    ]

    t0 = time.monotonic()
    idx = corpus.Index(cs)
    build = time.monotonic() - t0
    lines.append(f"建索引 {build:.2f}s，{len(idx.idf)} 个词条")

    # 每道题查20遍，看稳定后的单次延迟
    times = []
    for _ in range(20):
        for q in queries.QUERIES:
            t = time.monotonic()
            idx.search(q["q"], k=5)
            times.append((time.monotonic() - t) * 1000)
    lines.append(f"单次查询 {len(times)} 次：中位数 {statistics.median(times):.1f}ms，"
                 f"最快 {min(times):.1f}ms，最慢 {max(times):.1f}ms")

    # 两种命中：答案文件出现在前k块里，还是含答案的那一块本身被捞出来
    lines.append("")
    lines.append("答案文件 / 含答案的块，各自排在第几块：")
    detail = {}
    for q in queries.QUERIES:
        hits = idx.search(q["q"], k=max(max(KS), 20))
        paths = [p["path"] for _, p in hits]
        rank = next((i + 1 for i, p in enumerate(paths) if p == q["path"]), None)
        crank = next((i + 1 for i, (_, p) in enumerate(hits)
                      if p["path"] == q["path"] and q["chunk"] in p["text"]), None)
        detail[q["id"]] = {"target": q["path"], "rank": rank,
                           "chunk_rank": crank, "top": paths[:5]}
        file_mark = f"文件第{rank}块" if rank else "文件前十块都没有"
        chunk_mark = f"块第{crank}" if crank else "含答案的块没进前十"
        lines.append(f"  {q['id']} {q['path']:<22} {file_mark:<14} {chunk_mark}")
    for k in KS:
        got = sum(1 for d in detail.values() if d["rank"] and d["rank"] <= k)
        cgot = sum(1 for d in detail.values() if d["chunk_rank"] and d["chunk_rank"] <= k)
        lines.append(f"  recall@{k}: 文件 {got}/{len(queries.QUERIES)}，"
                     f"块 {cgot}/{len(queries.QUERIES)}")

    # 模型回答时看得到的材料有多大
    shown = []
    for q in queries.QUERIES:
        hits = idx.search(q["q"], k=5)
        shown.append(sum(len(p["text"]) for _, p in hits))
    lines.append("")
    lines.append(f"前5块的字符数：平均 {sum(shown) / len(shown):.0f}，"
                 f"最少 {min(shown)}，最多 {max(shown)}")

    text = "\n".join(lines)
    print(text)
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "retrieval.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(DATA, "retrieval.json"), "w", encoding="utf-8") as f:
        json.dump({"files": len(fs), "chunks": len(cs),
                   "chars": sum(sizes), "build_seconds": round(build, 2),
                   "median_ms": round(statistics.median(times), 1),
                   "min_ms": round(min(times), 1), "max_ms": round(max(times), 1),
                   "detail": detail}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
