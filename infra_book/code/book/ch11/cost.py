"""第十一章：从DeepSeek公开的一天，到每百万token的成本。

只做算术，分三部分。

一、收入：按DeepSeek推理系统概览给的token量和R1的价格，
    把“理论收入562,027美元、成本利润率545%”重算一遍，
    看收入分别来自哪里。
二、成本：概览给了每个节点平均每秒处理的输入和输出token，
    用它们反推prefill和decode各用了多少个节点，
    再把87,072美元的成本拆到输入和输出上。
三、计算器：给定每张卡每小时的价格、每秒出多少token、
    利用率，算每百万token的成本。

用法：
    python3 cost.py                       # 跑上面三部分
    python3 cost.py 2.0 1850 0.5          # 只算：每卡每小时2美元、
                                          # 每秒1850个token、利用率50%
"""
import sys

# DeepSeek推理系统概览，北京时间2025年2月27日中午到28日中午
NODES = 226.75            # 平均占用的节点数
GPUS = 8                  # 每个节点8张H800
GPU_HOUR = 2.0            # 概览假设的租金：每张卡每小时2美元
INPUT = 608e9             # 输入token
HIT = 342e9               # 其中命中硬盘KV缓存的
OUTPUT = 168e9            # 输出token
PREFILL_TPS = 73.7e3      # 每个节点prefill时平均每秒的输入token（含命中）
DECODE_TPS = 14.8e3       # 每个节点decode时平均每秒的输出token
# R1的价格，美元/百万token
P_HIT, P_MISS, P_OUT = 0.14, 0.55, 2.19

DAY = 24 * 3600
M = 1e6


def per_million(gpu_hour, tps, util=1.0):
    """一张卡每小时gpu_hour美元、每秒tps个token、利用率util时，
    每百万token的成本（美元）。"""
    return gpu_hour / (tps * 3600 * util / M)


def revenue():
    print("一  收入：全部按R1的价格算")
    rows = [
        ("输入，命中缓存", HIT, P_HIT),
        ("输入，未命中", INPUT - HIT, P_MISS),
        ("输出", OUTPUT, P_OUT),
    ]
    total = sum(n / M * p for _, n, p in rows)
    print("                   token（亿）  单价（美元）  收入（美元）  占比")
    for name, n, p in rows:
        r = n / M * p
        pad = 16 - sum(2 if ord(c) > 127 else 1 for c in name)
        print(f"  {name}{' ' * pad}{n / 1e8:10,.0f}{p:12.2f}"
              f"{r:14,.0f}{r / total:8.0%}")
    cost = NODES * GPUS * GPU_HOUR * 24
    print(f"  合计收入{total:,.0f}美元，成本{cost:,.0f}美元，"
          f"成本利润率{(total - cost) / cost:.0%}")
    return cost


def split(cost):
    print("\n二  成本：反推prefill和decode各用了多少节点")
    pre = INPUT / DAY / PREFILL_TPS
    dec = OUTPUT / DAY / DECODE_TPS
    print(f"  prefill：{INPUT / DAY / 1e6:.2f}百万token/秒 ÷ "
          f"{PREFILL_TPS / 1e3:.1f}千 = {pre:.1f}个节点")
    print(f"  decode： {OUTPUT / DAY / 1e6:.2f}百万token/秒 ÷ "
          f"{DECODE_TPS / 1e3:.1f}千 = {dec:.1f}个节点")
    print(f"  合计{pre + dec:.1f}个节点，概览给的平均值是{NODES}个")
    node_day = GPUS * GPU_HOUR * 24
    c_in, c_out = pre * node_day, dec * node_day
    print(f"  输入的成本{c_in:,.0f}美元，每百万token "
          f"{c_in / (INPUT / M):.3f}美元")
    print(f"  输出的成本{c_out:,.0f}美元，每百万token "
          f"{c_out / (OUTPUT / M):.3f}美元")
    print(f"  输出和输入每个token的成本之比：{(dec / OUTPUT) / (pre / INPUT):.1f}")


def calculator():
    print("\n三  计算器：每卡每小时2美元，每百万输出token的成本（美元）")
    tps_list = [100, 500, 1850, 4000]
    print("  每卡每秒输出" + "".join(f"{t:>9,}" for t in tps_list))
    for util in (1.0, 0.6, 0.3):
        cells = "".join(f"{per_million(GPU_HOUR, t, util):9.2f}"
                        for t in tps_list)
        print(f"  利用率{util:>4.0%}   {cells}")


def main():
    if len(sys.argv) == 4:
        gpu_hour, tps, util = map(float, sys.argv[1:])
        print(f"{per_million(gpu_hour, tps, util):.3f}美元/百万token")
        return
    split(revenue())
    calculator()


if __name__ == "__main__":
    main()
