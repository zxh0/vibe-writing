"""第十二章 · 一张卡装不下：数据并行和ZeRO各阶段，每张卡要多少内存

按ZeRO论文的算法，混合精度训练里每个参数要16字节：

    权重   2字节（fp16或bf16，前向、反向用）
    梯度   2字节
    优化器 12字节：fp32的权重副本4字节，AdamW的m、v各4字节

N张卡做数据并行，每张卡存一整份，16字节一个不少。ZeRO把它们切成N份：

    第1阶段  切优化器状态    2 + 2 + 12/N
    第2阶段  再切梯度        2 + (2 + 12)/N
    第3阶段  连权重也切      16/N（FSDP就是这一种）

只算和参数个数成正比的部分，激活值另算。先用ZeRO论文里的例子核对：
75亿参数、64张卡，论文给的是120GB、31.4GB、16.6GB、1.9GB。

运行（一两秒）：
    cd code
    uv run python book/ch12/memory.py
"""

import torch

from config import Config
from model import LLM

LLAMA32_1B = Config(vocab_size=128256, hidden_size=2048, num_hidden_layers=16,
                    num_attention_heads=32, num_key_value_heads=8,
                    intermediate_size=8192, max_position_embeddings=4096)
LLAMA2_7B = Config(vocab_size=32000, hidden_size=4096, num_hidden_layers=32,
                   num_attention_heads=32, num_key_value_heads=32,
                   intermediate_size=11008, max_position_embeddings=4096,
                   tie_word_embeddings=False)
STAGES = ["数据并行", "ZeRO-1", "ZeRO-2", "ZeRO-3"]


def width(s):
    return sum(2 if ord(c) > 0x2e80 else 1 for c in s)


def rjust(s, n):
    return " " * (n - width(s)) + s


def per_gpu(n, gpus):
    """每张卡上的字节数，按STAGES的顺序。"""
    return [16 * n,
            (2 + 2) * n + 12 * n / gpus,
            2 * n + (2 + 12) * n / gpus,
            16 * n / gpus]


def count(cfg):
    with torch.device("meta"):         # 只有形状，不分配内存
        return sum(p.numel() for p in LLM(cfg).parameters())


def show(label, n, gpus, unit=2**30, name="GiB"):
    cells = "".join(f"{b / unit:>10.2f}" for b in per_gpu(n, gpus))
    label += " " * (20 - width(label))
    print(f"{label}{n / 1e9:>7.2f}B{gpus:>6}{cells}  {name}")


def main():
    head = "".join(rjust(s, 10) for s in STAGES)
    print(" " * 20 + rjust("参数", 8) + rjust("卡数", 6) + head)
    show("ZeRO论文的例子", 7.5e9, 64, 1e9, "GB")
    for label, cfg in [("本书的模型", Config()),
                       ("Llama 3.2 1B的形状", LLAMA32_1B),
                       ("Llama 2 7B的形状", LLAMA2_7B)]:
        show(label, count(cfg), 8)


if __name__ == "__main__":
    main()
