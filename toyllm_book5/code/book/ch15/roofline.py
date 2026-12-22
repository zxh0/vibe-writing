"""量v5e的屋顶，再看线性层落在哪里。

    python book/ch15/roofline.py --json roofline.json

一、三个屋顶：HBM的带宽（512MiB的数组加1），矩阵单元的算力（方阵相乘），
向量单元的算力（在一小块数据上连做64次乘加）。
二、gate那个线性层（576到1536），一次喂T个词元，T从1到4096，算术强度越来
越高。权重只有1.7MB，反复用同一份，它会一直留在片上（第3章在T4上碰到过
同样的陷阱），所以“冷”的一列准备了很多份权重轮流用。
"""

import argparse
import json

from tpu import BW, PEAK, jax, lax, loop_time, rand, rpad, us, wait

D, F, COPIES = 576, 1536, 128


def dot(i, a, b):
    return a @ b


def cold(i, x, ws):
    """第i遍用第i份权重。"""
    return x @ lax.dynamic_index_in_dim(ws, i % COPIES, keepdims=False)


def madd(i, x, a, b):
    for _ in range(64):
        x = x * a + b
    return x


def roofs():
    x = wait(rand(0, (1 << 17, 1024), "float32"))              # 512MiB
    bw = 2 * x.size * 4 / loop_time(lambda i, x: x + 1, x, n=8)
    del x
    print(f"HBM带宽        {bw / 1e9:>8.0f}GB/s     官方{BW / 1e9:.0f}")
    out = {"bw": bw}
    for dtype in ("bfloat16", "float32"):
        for n in (2048, 4096, 8192):
            a, b = wait((rand(0, (n, n), dtype), rand(1, (n, n), dtype)))
            r = 2 * n**3 / loop_time(dot, a, b, n=10)
            out[f"mm {dtype} {n}"] = r
            note = f"官方{PEAK / 1e12:.0f}" if dtype == "bfloat16" else ""
            print(f"{dtype:<9}{n:>5}{r / 1e12:>8.1f}TFLOPS   {note}")
    for dtype in ("bfloat16", "float32"):
        x, a, b = wait((rand(0, (256, 1024), dtype),
                        rand(1, (256, 1024), dtype) / 8,
                        rand(2, (256, 1024), dtype)))
        r = 128 * x.size / loop_time(madd, x, a, b, n=200)
        out[f"vec {dtype}"] = r
        print(f"向量 {dtype:<9}{r / 1e12:>8.2f}TFLOPS")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    print(f"平台 {jax.default_backend()}\n\n一、屋顶")
    out = {"roofs": roofs(), "gate": []}

    print(f"\n二、gate线性层（{D}到{F}），bf16，一次喂T个词元")
    print(rpad("T", 6) + rpad("强度", 8) + rpad("上限", 10) + rpad("冷", 10)
          + rpad("冷/上限", 9) + rpad("TFLOPS", 9) + rpad("热", 10))
    w = wait(rand(1, (D, F)))
    ws = wait(rand(2, (COPIES, D, F)))
    for T in (1, 4, 16, 64, 128, 256, 1024, 4096):
        x = wait(rand(0, (T, D)))
        flops, nbytes = 2 * T * D * F, 2 * (T * D + D * F + T * F)
        lo = max(nbytes / BW, flops / PEAK)
        c = loop_time(cold, x, ws, n=2 * COPIES)
        h = loop_time(dot, x, w, n=2 * COPIES)
        out["gate"].append({"T": T, "flops": flops, "bytes": nbytes,
                            "bound": lo, "cold": c, "hot": h})
        print(f"{T:>6}{flops / nbytes:>8.1f}{us(lo):>10}{us(c):>10}"
              f"{c / lo:>8.1f}x{flops / c / 1e12:>9.2f}{us(h):>10}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
