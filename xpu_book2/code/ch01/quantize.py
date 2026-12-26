# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""训练一个认手写数字的小MLP，再把它量化成低位宽整数，比较准确率。"""
import gzip
import urllib.request
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent.parent / "data" / "mnist"
URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def load(name, offset):
    path = DATA / f"{name}.gz"
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL + path.name, path)
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, -1, offset)


def load_mnist():
    x = [load(f"{s}-images-idx3-ubyte", 16).reshape(-1, 784) / np.float32(255)
         for s in ("train", "t10k")]
    y = [load(f"{s}-labels-idx1-ubyte", 8) for s in ("train", "t10k")]
    return x[0], y[0], x[1], y[1]


def grads(x, y, W1, b1, W2, b2):
    """一个batch的前向和反向，返回四个梯度。"""
    h = np.maximum(x @ W1 + b1, 0)
    z = h @ W2 + b2
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p[np.arange(len(y)), y] -= 1
    dz = p / len(y)
    dh = (dz @ W2.T) * (h > 0)
    return x.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)


def train(x, y, epochs=10, batch=128, lr=0.1):
    rng = np.random.default_rng(0)
    params = [rng.standard_normal((784, 128)) * 0.05, np.zeros(128),
              rng.standard_normal((128, 10)) * 0.05, np.zeros(10)]
    params = [p.astype(np.float32) for p in params]
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for i in range(0, len(x), batch):
            idx = order[i:i+batch]
            for p, g in zip(params, grads(x[idx], y[idx], *params)):
                p -= lr * g
    return params


def quantize(t, bits):
    """对称量化：最大的绝对值对应最大的整数。"""
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(t).max() / qmax
    return np.clip(np.round(t / scale), -qmax, qmax).astype(np.int32), scale


def int_layer(x, W, b, bits):
    """输入和权重都量化成整数，整数乘加，最后乘回两个scale。"""
    qx, sx = quantize(x, bits)
    qW, sW = quantize(W, bits)
    acc = qx @ qW                       # 全是整数，在int32里累加
    return acc * np.float32(sx * sW) + b, np.abs(acc).max()


if __name__ == "__main__":
    x, y, xt, yt = load_mnist()
    W1, b1, W2, b2 = train(x, y)
    h = np.maximum(xt @ W1 + b1, 0)
    ref = (h @ W2 + b2).argmax(1)
    print(f"fp32  准确率 {(ref == yt).mean():.2%}")
    for bits in (8, 6, 4, 3, 2):
        h, m1 = int_layer(xt, W1, b1, bits)
        z, m2 = int_layer(np.maximum(h, 0), W2, b2, bits)
        out = z.argmax(1)
        print(f"int{bits}  准确率 {(out == yt).mean():.2%}  "
              f"与fp32判断不同的图片 {(out != ref).sum():>4} / {len(yt)}  "
              f"最大累加值 {max(m1, m2):,}")

    g = grads(x[:128], y[:128], W1, b1, W2, b2)[0]
    q, scale = quantize(W1, 8)
    step = 0.1 * np.abs(g)
    print(f"\nint8的一格: {scale:.2e}")
    print(f"一步更新的平均幅度: {step.mean():.2e}，最大幅度: {step.max():.2e}")
    print(f"更新能跨过半格的权重: {(step > scale / 2).mean():.2%}")
