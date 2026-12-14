"""第八章：几种芯片的算力、显存和带宽，以及它们对推理意味着什么。

不跑模型，只做算术。每种芯片取一张卡（一个芯片）的三个数：
  FP8稠密算力（每秒万亿次浮点运算）、HBM容量（GB）、HBM带宽（TB/s）。
出处见README；其中英伟达标的是稀疏算力，这里按它的脚注取一半作为稠密算力。

算三样东西：
  算力带宽比：每从显存读一个字节，能做多少次浮点运算；
  decode要多大的批：FP8权重每个参数1字节，批里每个token对每个参数
    做2次浮点运算（一次乘一次加），批为B时每读一字节做2B次运算，
    所以批要达到“算力带宽比/2”，计算单元才不闲着；
  放下DeepSeek-V3：6710亿参数，FP8每个参数1字节，至少要几张卡，
    还没算KV缓存和其他开销。

用法：python3 chips.py
"""
import math

GIB = 2 ** 30 / 1e9            # 1GiB合多少GB

CHIPS = [   # (名字, FP8稠密TFLOPS, HBM GB, HBM TB/s)
    ("H100 SXM", 3958 / 2, 80, 3.35),
    ("GB200里的一个B200", 20000 / 2 / 2, 372 / 2, 16 / 2),
    ("TPU v5p", 459, 95 * GIB, 2.765),
    ("TPU v6e（Trillium）", 918, 32 * GIB, 1.638),
    ("TPU7x（Ironwood）", 4614, 192 * GIB, 7.38),
    ("Trainium2", 20.8e3 / 16, 96, 46 / 16),
]
DEEPSEEK_V3 = 671e9            # 参数个数


def width(text):
    return sum(2 if ord(c) > 127 else 1 for c in text)


def main():
    print("芯片                 FP8算力  HBM容量  HBM带宽  算力带宽比 "
          " decode  放下DS-V3")
    print("                     TFLOPS       GB     TB/s  FLOP/字节 "
          "  的批    至少几张")
    for name, tflops, gb, tbs in CHIPS:
        ratio = tflops * 1e12 / (tbs * 1e12)
        need = math.ceil(DEEPSEEK_V3 / (gb * 1e9))
        print(name + " " * (20 - width(name))
              + f"{tflops:8,.0f}{gb:9.0f}{tbs:9.2f}{ratio:11.0f}"
              f"{ratio / 2:8.0f}{need:10d}")


if __name__ == "__main__":
    main()
