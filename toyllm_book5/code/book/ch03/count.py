"""数一数：一步前向计算里，每个算子要做多少次运算、搬多少字节。

    uv run python book/ch03/count.py                  # decode，fp16
    uv run python book/ch03/count.py --T 128 --L 128  # prefill

不跑模型，只按config.json里的形状算。每个算子算两样东西：浮点运算次数
（一次乘法或一次加法算一次），以及最少要读写多少字节（输入、权重各读一遍，
输出写一遍，中间结果不算）。两者相除是算术强度。再按显存带宽和峰值算力，
估出每个算子最快要多久：搬数据要的时间和计算要的时间，取大的那个。

默认的带宽是前两章实测的每秒239GB，峰值算力是NVIDIA公布的T4规格。
"""

import argparse

from gpu import pad, rpad
from model import MODEL_DIR, Config

PEAK = {"float32": 8.1e12, "float16": 65e12}    # T4规格，FLOPS
SIZE = {"float32": 4, "float16": 2}


def ops(cfg, T, L):
    """返回[(算子, 每步调用次数, 每次的运算次数, 每次读写的元素个数)]。

    T是这一次喂进去的词元数，L是算上这一次、缓存里一共有多少个词元。
    """
    d, f, v = cfg.dim, cfg.ffn_dim, cfg.vocab
    hd, h, kv = cfg.head_dim, cfg.n_heads, cfg.n_kv_heads
    n = cfg.n_layers

    def linear(din, dout):                       # 读x和权重，写y
        return 2 * T * din * dout, T * din + din * dout + T * dout

    rows = [("embedding", 1, 0, 2 * T * d)]
    rows.append(("rms_norm", 2 * n + 1, 4 * T * d, 2 * T * d + d))
    for name, din, dout in (("linear q", d, h * hd), ("linear k", d, kv * hd),
                            ("linear v", d, kv * hd), ("linear o", h * hd, d),
                            ("linear gate", d, f), ("linear up", d, f),
                            ("linear down", f, d)):
        rows.append((name, n, *linear(din, dout)))
    rows.append(("rope q", n, 3 * T * h * hd, 4 * T * h * hd))
    rows.append(("rope k", n, 3 * T * kv * hd, 4 * T * kv * hd))
    rows.append(("cache_write", 2 * n, 0, 2 * T * kv * hd))
    # 注意力：QK^T和PV各2*h*T*L*hd次，softmax算每个分数约5次；
    # 读q、整段K和V（每组只读一遍），写输出
    rows.append(("attention", n, 4 * h * T * L * hd + 5 * h * T * L,
                 2 * h * T * hd + 2 * kv * L * hd))
    rows.append(("silu_mul", n, 5 * T * f, 3 * T * f))
    rows.append(("add", 2 * n, T * d, 3 * T * d))
    rows.append(("lm_head", 1, *linear(d, v)[:1], T * d + v * d + T * v))
    return rows


def fmt(x):
    for unit, k in (("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if x >= k:
            return f"{x / k:.2f}{unit}"
    return f"{x:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=1, help="这一次喂几个词元")
    ap.add_argument("--L", type=int, default=129, help="缓存里一共几个词元")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--bw", type=float, default=239e9, help="显存带宽，B/s")
    ap.add_argument("--peak", type=float, default=None, help="峰值算力，FLOPS")
    args = ap.parse_args()
    cfg = Config(MODEL_DIR / "config.json")
    size, peak = SIZE[args.dtype], args.peak or PEAK[args.dtype]
    ridge = peak / args.bw

    print(f"T={args.T}，L={args.L}，{args.dtype}；带宽{args.bw / 1e9:.0f}GB/s，"
          f"峰值{peak / 1e12:.1f}TFLOPS，拐点 {ridge:.0f} 次/字节")
    print(pad("算子", 13) + rpad("次数", 4) + rpad("运算/次", 11)
          + rpad("字节/次", 10) + rpad("强度", 6) + rpad("上限/次", 9)
          + rpad("合计(us)", 10) + "  受限于")
    tot_flops = tot_bytes = tot_time = 0
    for name, count, flops, elems in ops(cfg, args.T, args.L):
        nbytes = elems * size
        t_mem, t_cmp = nbytes / args.bw, flops / peak
        t = max(t_mem, t_cmp)
        tot_flops += count * flops
        tot_bytes += count * nbytes
        tot_time += count * t
        print(f"{name:<13}{count:>4}{fmt(flops):>11}{fmt(nbytes):>10}"
              f"{flops / nbytes:>6.1f}{t * 1e6:>9.2f}{count * t * 1e6:>10.1f}"
              f"  {'带宽' if t_mem >= t_cmp else '算力'}")
    print(f"\n合计：{fmt(tot_flops)}次运算，{fmt(tot_bytes)}字节，"
          f"平均强度 {tot_flops / tot_bytes:.1f} 次/字节")
    print(f"每个算子各算各的，加起来最快 {tot_time * 1e3:.3f}ms，"
          f"每秒 {1 / tot_time:.0f} 步")


if __name__ == "__main__":
    main()
