"""第七章：KV缓存存多久、存多少、从哪里取。

不跑模型，分两部分。

一、取回还是重算：一段32k token前缀的KV缓存，从不同的存储层取回要多久，
    和重新prefill一遍比一比。带宽和算力都是假设的量级，见下面的常数。

二、存多久：模拟很多段多轮对话。每一轮的输入是到目前为止的全部历史，
    上一轮写下的缓存如果还没过期，这一轮就能命中整段历史；
    每次命中都会让缓存重新计时。比较几种保留时长下：
      命中率：命中缓存的输入token占全部输入token的比例；
      存储量：平均每秒进来1个输入token，要同时存着多少个token的KV缓存。
    最后按DeepSeek一天6080亿输入token的流量，换算成要存多少字节。

用法：python3 cache_sim.py
"""
import math
import random

GIB = 2 ** 30
PREFIX = 32768                 # 一段前缀有多少token
KV_PER_TOKEN = {               # 每token的KV缓存字节数，来自第三章kv_size.py
    "DeepSeek-V3": 68.6 * 1024,
    "Qwen2.5-72B": 320 * 1024,
}
TIERS = [                      # (名字, 读带宽 字节/秒)，都是假设的量级
    ("显存", 3.35e12),
    ("本机内存（PCIe）", 50e9),
    ("本机SSD", 10e9),
    ("分布式存储（3FS）", 40 * GIB),  # 3FS README：所有KV缓存客户端的读峰值
]
PREFILL_FLOPS = {              # prefill一个token要多少次浮点运算（只算矩阵乘）
    "DeepSeek-V3": 2 * 37e9,   # 按每个token激活的参数算
    "Qwen2.5-72B": 2 * 72e9,
}
GPU_FLOPS = 5e14               # 一张卡实际能跑到的每秒浮点运算，假设
GPUS = 8

SESSIONS = 20000
SEED = 2026
TTLS = [("5分钟", 300), ("1小时", 3600), ("24小时", 86400), ("永不过期", math.inf)]
DAILY_INPUT = 608e9            # DeepSeek公开的24小时输入token数


def width(text):
    return sum(2 if ord(c) > 127 else 1 for c in text)


def left(text, n):
    return text + " " * (n - width(text))


def fmt_time(s):
    return f"{s * 1000:8.0f}毫秒" if s < 10 else f"{s:8.1f}秒  "


def part1():
    print(f"一  取回一段{PREFIX}个token的前缀，还是重新算")
    for model, per in KV_PER_TOKEN.items():
        size = PREFIX * per
        print(f"\n{model}，KV缓存{size / GIB:.2f}GiB")
        for name, bw in TIERS:
            print("  " + left(f"从{name}取回", 28) + fmt_time(size / bw))
        t = PREFIX * PREFILL_FLOPS[model] / (GPU_FLOPS * GPUS)
        print("  " + left(f"用{GPUS}张卡重新prefill", 28) + fmt_time(t))


def gap(rng):
    """两轮对话之间隔多久（秒）：大多很快，少数去开了个会，偶尔第二天再来。"""
    r = rng.random()
    if r < 0.70:
        return rng.lognormvariate(math.log(40), 0.8)
    if r < 0.95:
        return rng.lognormvariate(math.log(600), 1.0)
    return rng.lognormvariate(math.log(4 * 3600), 1.0)


def sessions(rng):
    for _ in range(SESSIONS):
        turns = min(30, 1 + int(rng.expovariate(1 / 5)))
        first = int(rng.lognormvariate(math.log(2000), 0.8))
        adds = [int(rng.lognormvariate(math.log(600), 0.7))
                for _ in range(turns - 1)]
        yield first, adds, [gap(rng) for _ in range(turns - 1)]


def part2():
    print("\n二  存多久：命中率和要存的量")
    data = list(sessions(random.Random(SEED)))
    print(f"{SESSIONS}段对话，"
          f"共{sum(1 + len(a) for _, a, _ in data):,}轮")
    rate = DAILY_INPUT / 86400
    print(f"按DeepSeek的流量（每秒{rate / 1e6:.2f}百万个输入token）换算存储量\n")
    print("保留时长      命中率   每秒1个输入token   DeepSeek-V3的KV缓存")
    print("                         要同时存的token")
    for name, ttl in TTLS:
        total = hit = 0
        stored = 0.0                       # token × 秒
        for first, adds, gaps in data:
            size = first
            total += size
            for add, g in zip(adds, gaps):
                if g <= ttl:
                    hit += size
                    stored += size * g     # 一直存到下一轮
                else:
                    stored += size * ttl   # 存满保留时长后过期
                size += add
                total += size
            if ttl < math.inf:
                stored += size * ttl       # 最后一轮写下的缓存
        if ttl == math.inf:
            print(f"{left(name, 10)}{hit / total:8.1%}      （一直增长）")
            continue
        per = stored / total
        tib = per * rate * KV_PER_TOKEN["DeepSeek-V3"] / 2 ** 40
        print(f"{left(name, 10)}{hit / total:8.1%}{per:18,.0f}"
              f"{tib:19,.1f}TiB")


def main():
    part1()
    part2()


if __name__ == "__main__":
    main()
