"""矩阵的边长是不是128的倍数，差别有多大。

    python book/ch15/align.py --json align.json

C = A B，A是(M, K)，B是(K, N)，bf16。每次只改一条边，另外两条固定成4096，
看每次乘法要多久，实际的算力有多少TFLOPS。如果硬件按128一格地算，那么边长
从128变成129，时间就该多出一格。最后看模型里真实的形状：线性层从576到1536，
576不是128的倍数，和补齐到640的比。
"""

import argparse
import json

from tpu import PEAK, jax, loop_time, rand, us, wait

SWEEP = (32, 64, 96, 127, 128, 129, 160, 192, 224, 255, 256, 257, 384, 512)
BIG = 4096


def dot(i, a, b):
    return a @ b


def measure(M, K, N, n=20):
    a, b = wait((rand(0, (M, K)), rand(1, (K, N))))
    t = loop_time(dot, a, b, n=n)
    return {"M": M, "K": K, "N": N, "seconds": t,
            "tflops": 2 * M * K * N / t / 1e12}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    print(f"平台 {jax.default_backend()}，bf16，"
          f"官方峰值{PEAK / 1e12:.0f}TFLOPS")
    out = {}
    for side in "MKN":
        fixed = "、".join(s for s in "MKN" if s != side)
        print(f"\n只改{side}，{fixed}都是{BIG}")
        print(f"{side:>6}      耗时    TFLOPS")
        out[side] = []
        for s in SWEEP:
            r = measure(**{**dict(M=BIG, K=BIG, N=BIG), side: s})
            out[side].append(r)
            print(f"{s:>6}{us(r['seconds']):>10}{r['tflops']:>10.1f}")
    print("\n模型里的线性层，一次喂M个词元")
    print("     M     K     N      耗时    TFLOPS")
    out["model"] = []
    for M in (1, 8, 128, 1024):
        for K in (576, 640):
            r = measure(M, K, 1536, n=100)
            out["model"].append(r)
            print(f"{M:>6}{K:>6}{1536:>6}{us(r['seconds']):>10}"
                  f"{r['tflops']:>10.2f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
