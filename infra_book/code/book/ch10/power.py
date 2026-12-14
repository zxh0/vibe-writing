"""第十章：一个推理集群要多少电，摊到每个token是多少。

只做算术，分两部分。

一、DeepSeek的推理集群：第一章引用的24小时数据，平均226.75个节点、
    每个节点8张H800，一天输入6080亿、输出1680亿个token。
    每张卡的功率按H100 SXM的最大热设计功耗700瓦算（H800没有公开，
    这是假设）；整机的其他部分（CPU、内存、网卡、风扇）按卡的一半算，
    机房的电能使用效率（PUE）按1.1算，这两个也是假设。
    卡并不总是跑满700瓦，所以这是一个偏高的估计。

二、一吉瓦能放多少张卡：按上面的整机和机房系数，一张700瓦的卡
    摊到多少电，一吉瓦能放多少张；再对照Anthropic公告里
    “最多一百万个TPU、远超一吉瓦”。

用法：python3 power.py
"""

NODES = 226.75
GPUS_PER_NODE = 8
GPU_WATTS = 700          # H100 SXM的最大热设计功耗，H800按同样算（假设）
HOST_FACTOR = 1.5        # 整机 = 卡 × 1.5（假设）
PUE = 1.1                # 机房总用电 / IT设备用电（假设）
INPUT_TOKENS = 608e9
OUTPUT_TOKENS = 168e9
GW = 1e9


def main():
    gpus = NODES * GPUS_PER_NODE
    print("一  DeepSeek推理集群一天的用电（偏高的估计）")
    print(f"  平均在线的卡：{gpus:,.0f}张")
    levels = [
        ("只算卡", 1, 1),
        ("加上整机", HOST_FACTOR, 1),
        ("再加机房", HOST_FACTOR, PUE),
    ]
    print("               功率      一天用电   每千个输出   每百万个token")
    print("             （千瓦）  （千瓦时）  token（瓦时）  （瓦时，含输入）")
    for name, host, pue in levels:
        kw = gpus * GPU_WATTS * host * pue / 1000
        kwh = kw * 24
        per_out = kwh * 1000 / (OUTPUT_TOKENS / 1000)      # 瓦时/千输出token
        per_all = kwh * 1000 / ((INPUT_TOKENS + OUTPUT_TOKENS) / 1e6)
        pad = 10 - sum(2 if ord(c) > 127 else 1 for c in name)
        print(f"  {name}{' ' * pad}{kw:8,.0f}{kw * 24:13,.0f}"
              f"{per_out:13.2f}{per_all:16.0f}")

    print("\n二  一吉瓦能放多少张卡")
    per_gpu = GPU_WATTS * HOST_FACTOR * PUE
    print(f"  一张{GPU_WATTS}瓦的卡，算上整机和机房：{per_gpu:,.0f}瓦")
    print(f"  一吉瓦能放：{GW / per_gpu:,.0f}张")
    print(f"  DeepSeek那天的平均规模约是一吉瓦的"
          f"1/{GW / (gpus * per_gpu):,.0f}")
    print(f"  一百万个芯片用一吉瓦：每个芯片摊到{GW / 1e6:,.0f}瓦")


if __name__ == "__main__":
    main()
