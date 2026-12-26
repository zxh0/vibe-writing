# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""用指令运行第1章的手写数字网络：精确层核对结果，估算层看时间。"""
import sys
from math import ceil
from pathlib import Path

import numpy as np

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / f"ch0{n}") for n in (1, 3, 8)]
from chip import reference
from control import gather, generate, run, timeline
from isa import decode, parse
from mlp import convert
from quant import asymmetric
from quantize import load_mnist, train

CLOCK, S, HALF = 700e6, 256, 2048
DRAM = ceil(S * S / (34e9 / CLOCK))         # 读一块权重的拍数
PCIE = S / (16e9 / CLOCK)                   # 主机传一行（256字节）的拍数
SHAPES = [(64, 784, 128), (64, 128, 10)]


def network():
    x, y, xt, yt = load_mnist()
    W1, b1, W2, b2 = train(x, y)
    sample = x[:1000]
    h = np.maximum(sample @ W1 + b1, 0)
    _, sx, zx = asymmetric(sample)
    first, sh, zh = convert(W1, b1, sx, zx, h)
    second, _, _ = convert(W2, b2, sh, zh, h @ W2 + b2)
    qx = np.clip(np.round(xt / sx) + zx, -128, 127).astype(np.int64)
    return qx, yt, [first, second]


if __name__ == "__main__":
    program = generate(SHAPES, S, HALF)
    times = timeline(program, S, DRAM, HALF, host=PCIE)
    print("256×256的芯片，一次处理64张图片                开始    结束")
    for p, (a, b) in zip(program, times):
        print(f"{str(p):<44}{a:>8,.0f}{b:>8,.0f}")
    print(f"{len(program)}条指令，{12 * len(program)}个字节，"
          f"共{times[-1][1]:,.0f}拍，{times[-1][1] / CLOCK * 1e6:.1f}微秒")

    qx, yt, layers = network()
    n, s = 16, 16
    small = generate([(n, 784, 128), (n, 128, 10)], s, 16)
    # 转成文本，再转成字节，再译码，确认什么都没有丢
    small = [decode(parse(str(p)).encode()) for p in small]
    rows, t = run(small, qx[:n], layers, s, dram=6, half=16)
    out = gather(rows, n, 10)
    print(f"\n{s}×{s}的精确层，{len(small)}条指令，{t:,}拍")
    print(f"输出和NumPy相同: {(out == reference(qx[:n], layers)).all()}，"
          f"答对{(out.argmax(1) == yt[:n]).sum()}/{n}")
