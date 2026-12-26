# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""把第1章的MNIST小网络量化，放到芯片上从头跑到尾。"""
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / "ch01"), str(CODE / "ch03")]
from chip import Layer, reference, run
from quant import asymmetric, fixed_point, symmetric
from quantize import load_mnist, train


def convert(W, b, sx, zx, out):
    """把一层浮点网络变成Layer。out是校准时记录的输出，用来定范围。"""
    qw, sw, _ = symmetric(W)
    _, sy, zy = asymmetric(out)
    # 零点的修正只和权重有关，提前并进偏置
    bias = np.round(b / (sx * sw)).astype(np.int64) - zx * qw.sum(0)
    return Layer(qw, bias, *fixed_point(sx * sw / sy), zy), sy, zy


if __name__ == "__main__":
    x, y, xt, yt = load_mnist()
    W1, b1, W2, b2 = train(x, y)
    sample = x[:1000]                       # 用1000张训练图片来校准
    h = np.maximum(sample @ W1 + b1, 0)
    _, sx, zx = asymmetric(sample)
    first, sh, zh = convert(W1, b1, sx, zx, h)
    second, _, _ = convert(W2, b2, sh, zh, h @ W2 + b2)
    layers = [first, second]

    ref = (np.maximum(xt @ W1 + b1, 0) @ W2 + b2).argmax(1)
    qx = np.clip(np.round(xt / sx) + zx, -128, 127).astype(np.int64)
    out = reference(qx, layers).argmax(1)
    print(f"输入、隐藏层、输出的零点: {zx}, {first.zero}, {second.zero}")
    print(f"一万张图片的准确率: fp32 {(ref == yt).mean():.2%}，"
          f"全整数 {(out == yt).mean():.2%}")

    n, S = 16, 16
    Y, t = run(qx[:n], layers, S, dram=6, half=16)
    print(f"\n{S}×{S}的精确层，一次运行{n}张图片，共{t:,}拍")
    print(f"输出和NumPy逐个相同: {(Y == reference(qx[:n], layers)).all()}")
    print(f"芯片的判断: {Y.argmax(1).tolist()}")
    print(f"正确的答案: {yt[:n].tolist()}")
