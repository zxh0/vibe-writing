"""第十三章：安全检查的几笔账。

只做算术，只用标准库，分三部分。

一、分类器的额外算力：Anthropic公布的两代宪法分类器，
    额外算力分别是23.7%和约1%，误拒率分别上升0.38%和为0.05%。
    换算到第十一章的每百万输出token成本上，以及每百万个
    无害请求里会误拒多少个。
二、级联：第一级便宜的分类器看全部流量，只把可疑的转给
    第二级贵的分类器。总开销 = 第一级 + 转交比例 × 第二级。
    第二级按Anthropic说的“交换分类器”多50%算，第一级的开销
    是假设。
三、保留30天要存多少：按DeepSeek一天的token量，每个token
    按4个字节的文本算（假设），保留30天的原文要多大。

用法：python3 safety.py
"""

COST_OUT = 0.30          # 第十一章：DeepSeek每百万输出token的GPU成本（美元）
GENERATIONS = [
    # 名字, 额外算力, 无害请求的误拒率（第一代是“上升了”多少）
    ("第一代（2025年2月）", 0.237, "上升0.38%", 0.0038),
    ("第二代（2026年1月）", 0.01, "为0.05%", 0.0005),
]

STAGE2 = 0.50            # 第二级：交换分类器，按Anthropic说的多50%算力
STAGE1 = (0.002, 0.005)  # 第一级：探针的开销（假设）

TOKENS_PER_DAY = 608e9 + 168e9   # DeepSeek一天的输入加输出
BYTES_PER_TOKEN = 4              # 假设
DAYS = 30


def overhead():
    print("一  两代分类器的代价")
    print("                       额外算力  每百万输出token   每百万个无害请求")
    print("                                 成本（美元）      多误拒/误拒")
    print(f"  不加分类器{' ' * 12}{0:6.1%}{COST_OUT:13.3f}")
    for name, extra, label, rate in GENERATIONS:
        pad = 22 - sum(2 if ord(c) > 127 else 1 for c in name)
        print(f"  {name}{' ' * pad}{extra:6.1%}{COST_OUT * (1 + extra):13.3f}"
              f"{rate * 1e6:14,.0f}个（{label}）")


def cascade():
    print("\n二  级联：第一级看全部，第二级只看转交的（第二级开销50%）")
    fs = (0.01, 0.02, 0.05, 0.10, 1.0)
    print("  第一级开销   转交比例" + "".join(f"{f:>8.0%}" for f in fs))
    for s1 in STAGE1:
        cells = "".join(f"{s1 + f * STAGE2:8.1%}" for f in fs)
        print(f"  {s1:>8.1%}             {cells}")


def retention():
    print("\n三  保留30天的原文要存多少（每个token按4字节算）")
    per_day = TOKENS_PER_DAY * BYTES_PER_TOKEN
    print(f"  一天{TOKENS_PER_DAY / 1e8:,.0f}亿个token × 4字节 = "
          f"{per_day / 1e12:.1f}TB")
    print(f"  保留{DAYS}天：{per_day * DAYS / 1e12:,.0f}TB")


def main():
    overhead()
    cascade()
    retention()


if __name__ == "__main__":
    main()
