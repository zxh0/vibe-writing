# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""激活单元的功能：偏置、缩放、ReLU、查表和池化。全是整数运算。"""
import numpy as np


def rescale(acc, bias, m0, shift, zero=-128, low=-128):
    """32位累加值变成8位输出。low取zero，就顺便完成了ReLU。"""
    acc = acc + bias                                # 调用者传入64位整数
    q = (acc * m0 + (1 << (shift - 1))) >> shift    # 乘法、舍入、右移
    return np.clip(q + zero, low, 127)              # 加零点、截断


def max_pool(rows, width):
    """rows按图像从左到右、从上到下排列，每行是一个像素的所有通道。"""
    img = rows.reshape(-1, width, rows.shape[1])
    img = np.maximum(img[0::2], img[1::2])
    return np.maximum(img[:, 0::2], img[:, 1::2]).reshape(-1, rows.shape[1])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def lookup(q, bits, f, lo, hi):
    """q是bits位的输入，高位查表；还有剩余的低位，就在相邻两项间插值。"""
    size, frac = 256, bits - 8
    middle = 0.5 if frac == 0 else 0        # 不插值时，取每一格的中点
    points = lo + (hi - lo) * (np.arange(size + 1) + middle) / size
    table = np.round(f(points) * 256 * 256).astype(np.int64)    # 16位定点
    i, rest = q >> frac, q & ((1 << frac) - 1)
    y = (table[i] << frac) + (table[i+1] - table[i]) * rest
    return (y + (1 << (frac + 7))) >> (frac + 8)    # 输出的一格是1/256


if __name__ == "__main__":
    x = np.linspace(-8, 7.99, 200_001)
    best = sigmoid(x) * 256                 # 理想的输出，以1/256为一格
    print("sigmoid，输入范围-8到8，256项的表，输出8位")
    print("表的输入        平均误差(格)   最大误差(格)")
    for bits in (8, 12, 16):
        q = np.clip(np.floor((x + 8) / 16 * 2 ** bits), 0, 2 ** bits - 1)
        e = np.abs(lookup(q.astype(np.int64), bits, sigmoid, -8, 8) - best)
        name = f"{bits}位" + ("，直接查" if bits == 8 else "，加插值")
        print(f"{name:<{12 - (bits == 8)}}{e.mean():>9.2f}{e.max():>14.2f}")

    print("\n一个2×2的最大池化，输入是4×4的单通道图像")
    img = np.array([[1, 5, 2, 0], [3, 4, 8, 1], [0, 0, 6, 7], [9, 2, 3, 3]])
    print(max_pool(img.reshape(-1, 1), 4).reshape(2, 2).tolist())

    mult = 18.24                # 第3章：32位乘法器的门数相当于几个8位的
    print(f"\n256列各放一个32位乘法器，相当于{256 * mult:,.0f}个8位乘法器，"
          f"是阵列的{256 * mult / 65536:.1%}")
