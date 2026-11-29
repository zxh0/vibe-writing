"""第十一章 · 全量微调和LoRA，各要多少内存

只算和参数个数成正比的那几样，不算激活值（它跟着批大小和序列长度走）：

    全量微调   权重4字节 + 梯度4字节 + AdamW的m、v各4字节 = 每个参数16字节
    LoRA       基座只要权重，4字节（fp32）或2字节（bf16）；
               A和B照全量微调算，每个16字节
    QLoRA      基座量化到4位，每个参数半个字节；A和B照旧

两个模型：本书的26.7M，和一个Llama 2 7B形状的模型（32层，d=4096，
不共享词嵌入）。模型建在meta设备上，只有形状，不占内存，数得出参数
个数就够了。LoRA都是秩8，加在每层的7个线性层上。

运行（一两秒）：
    cd code
    uv run python book/ch11/memory.py
"""

import torch

from config import Config
from lora import add_lora, count_trainable
from model import LLM

LLAMA2_7B = Config(vocab_size=32000, hidden_size=4096, num_hidden_layers=32,
                   num_attention_heads=32, num_key_value_heads=32,
                   intermediate_size=11008, max_position_embeddings=4096,
                   tie_word_embeddings=False)


def width(s):
    return sum(2 if ord(c) > 0x2e80 else 1 for c in s)


def gib(n):
    return f"{n / 2**30:.2f} GiB" if n < 2**30 else f"{n / 2**30:.1f} GiB"


def report(label, cfg):
    with torch.device("meta"):
        model = LLM(cfg)
        n = sum(p.numel() for p in model.parameters())
        lora = count_trainable(add_lora(model, r=8))
    print(f"{label}：参数 {n:,} 个，LoRA {lora:,} 个（{lora / n:.2%}）")
    for name, base, extra in [("全量微调", 16 * n, 0),
                              ("LoRA，基座fp32", 4 * n, 16 * lora),
                              ("LoRA，基座bf16", 2 * n, 16 * lora),
                              ("QLoRA，基座4位", n // 2, 16 * lora)]:
        gap = " " * (16 - width(name))
        print(f"  {name}{gap}{gib(base + extra):>10}")


def main():
    report("本书的模型", Config())
    print()
    report("Llama 2 7B的形状", LLAMA2_7B)


if __name__ == "__main__":
    main()
