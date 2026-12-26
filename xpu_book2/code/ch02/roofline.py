# /// script
# requires-python = ">=3.10"
# ///
"""batch从1变到256时，一个全连接网络在CPU和GPU上最多能达到峰值的多少。

硬件参数来自TPU v1论文的表2，都按单个芯片算。
"""
# 名字: (峰值TOPS, 内存带宽GB/s, 每个权重的字节数)
CHIPS = {"Haswell CPU, int8": (2.6, 51, 1), "K80 GPU, fp32": (2.8, 160, 4)}
BATCHES = [1, 4, 16, 64, 256]


def intensity(batch, weight_bytes):
    """只算权重的读取：每个权重读一次，做batch次乘加，每次记2次运算。"""
    return 2 * batch / weight_bytes


def attainable(peak_tops, gbps, ops_per_byte):
    return min(peak_tops, gbps * ops_per_byte / 1000)


if __name__ == "__main__":
    for name, (peak, bw, wb) in CHIPS.items():
        ridge = peak * 1000 / bw
        print(f"{name}: 峰值 {peak} TOPS，带宽 {bw} GB/s，"
              f"拐点 {ridge:.1f} 次/字节")
        print(f"  batch至少要到 {ridge * wb / 2:.1f} 才能越过拐点")
        for b in BATCHES:
            i = intensity(b, wb)
            t = attainable(peak, bw, i)
            print(f"  batch {b:>3}  算术强度 {i:>6.1f}  "
                  f"上限 {t:>5.2f} TOPS  {t / peak:>6.1%}")

    print("\n每瓦、每平方毫米的峰值算力（功耗按TDP）")
    for name, tops, watt, mm2 in (("Haswell", 2.6, 145, 662), ("K80", 2.8, 150, 561)):
        print(f"{name:<8} {tops / watt:.4f} TOPS/W   {tops / mm2:.4f} TOPS/mm2")

    goal, watt, mhz = 10 * 2.8, 75, 700
    macs = goal * 1e12 / (2 * mhz * 1e6)
    print(f"\n目标 {goal:.0f} TOPS，{watt} W: {goal / watt:.2f} TOPS/W，"
          f"是K80的 {goal / watt / (2.8 / 150):.0f} 倍")
    print(f"时钟 {mhz} MHz 时需要 {macs:,.0f} 个MAC，"
          f"排成正方形边长约 {macs ** 0.5:.0f}")
