"""把第3章的账在v5e上重算一遍：一步前向计算，每个算子最快要多久。

    python book/ch15/count.py                  # decode，bf16
    python book/ch15/count.py --T 128 --L 128  # prefill

算法和第3章的count.py完全一样，只按config.json里的形状算：运算次数、
最少要读写的字节数，再按带宽和峰值算力取大的那个。这里把T4和v5e放在一起，
两边都用16位的精度。v5e用官方规格，T4用实测的带宽和官方的峰值。
"""

import argparse
import json
from pathlib import Path

CONFIG = (Path(__file__).resolve().parents[2] / "models" / "SmolLM2-135M"
          / "config.json")
CHIPS = {"T4": (239e9, 65e12), "v5e": (819e9, 197e12)}   # 带宽，峰值


def ops(c, T, L):
    """返回[(算子, 每步调用次数, 每次的运算次数, 每次读写的元素个数)]。"""
    d, f, v = c["hidden_size"], c["intermediate_size"], c["vocab_size"]
    n, h = c["num_hidden_layers"], c["num_attention_heads"]
    kv, hd = c["num_key_value_heads"], d // h

    def linear(din, dout):                       # 读x和权重，写y
        return 2 * T * din * dout, T * din + din * dout + T * dout

    return [
        ("embedding", 1, 0, 2 * T * d),
        ("rms_norm", 2 * n + 1, 4 * T * d, 2 * T * d + d),
        ("linear q", n, *linear(d, h * hd)),
        ("linear k", n, *linear(d, kv * hd)),
        ("linear v", n, *linear(d, kv * hd)),
        ("linear o", n, *linear(h * hd, d)),
        ("linear gate", n, *linear(d, f)),
        ("linear up", n, *linear(d, f)),
        ("linear down", n, *linear(f, d)),
        ("rope q", n, 3 * T * h * hd, 4 * T * h * hd),
        ("rope k", n, 3 * T * kv * hd, 4 * T * kv * hd),
        ("cache_write", 2 * n, 0, 2 * T * kv * hd),
        ("attention", n, 4 * h * T * L * hd + 5 * h * T * L,
         2 * h * T * hd + 2 * kv * L * hd),
        ("silu_mul", n, 5 * T * f, 3 * T * f),
        ("add", 2 * n, T * d, 3 * T * d),
        ("lm_head", 1, *linear(d, v)),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=1, help="这一次喂几个词元")
    ap.add_argument("--L", type=int, default=129, help="缓存里一共几个词元")
    args = ap.parse_args()
    rows = ops(json.loads(CONFIG.read_text()), args.T, args.L)
    print(f"T={args.T}，L={args.L}，每个数2字节；合计的单位是us")
    for chip, (bw, peak) in CHIPS.items():
        print(f"  {chip:<4} 带宽{bw / 1e9:.0f}GB/s，"
              f"峰值{peak / 1e12:.0f}TFLOPS，拐点 {peak / bw:.0f} 次/字节")
    print("算子         次数    强度" + "".join(
        f"{c + '合计':>10}  受限于" for c in CHIPS))
    total = dict.fromkeys(CHIPS, 0.0)
    for name, count, flops, elems in rows:
        nbytes = elems * 2
        line = f"{name:<13}{count:>4}{flops / nbytes:>8.1f}"
        for chip, (bw, peak) in CHIPS.items():
            t = max(nbytes / bw, flops / peak) * count
            total[chip] += t
            why = "带宽" if nbytes / bw >= flops / peak else "算力"
            line += f"{t * 1e6:>12.1f}    {why}"
        print(line)
    print()
    for chip, t in total.items():
        print(f"{chip:<4} 每个算子各算各的，加起来最快 {t * 1e3:.3f}ms，"
              f"每秒 {1 / t:.0f} 步")


if __name__ == "__main__":
    main()
