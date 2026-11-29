"""第十二章 · 两个进程和一个进程，训出来的是不是一回事

读两次运行的log.jsonl，逐步比训练loss和验证loss，打印最大的差。两次用的
数据完全一样（train_ddp.py保证了这一点），差别只来自求和的顺序。

运行（先按train_ddp.py里的两条命令各跑一次）：
    cd code
    uv run python book/ch12/compare_logs.py runs/ddp1 runs/ddp2
"""

import argparse
import json
from pathlib import Path


def read(run):
    recs = [json.loads(line) for line in (run / "log.jsonl").open()]
    return {r["step"]: r for r in recs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    args = ap.parse_args()
    a, b = read(args.a), read(args.b)
    for key in ("loss", "val_loss"):
        pairs = [(s, a[s][key], b[s][key]) for s in sorted(a)
                 if s in b and key in a[s] and key in b[s]]
        s, x, y = max(pairs, key=lambda p: abs(p[1] - p[2]))
        print(f"{key:<9}比了{len(pairs)}步，最大的差在第{s}步："
              f"{x:.6f} 和 {y:.6f}，差 {abs(x - y):.1e}")
    ta, tb = a[max(a)]["time"], b[max(b)]["time"]
    print(f"纯训练用时：{args.a.name} {ta:.0f}秒，{args.b.name} {tb:.0f}秒")


if __name__ == "__main__":
    main()
