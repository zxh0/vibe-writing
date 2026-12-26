# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""把第1章的int8 MLP放到不同位宽的累加器上，看溢出会怎样影响准确率。"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parents[1] / "ch01"))
from quantize import load_mnist, quantize, train


def matmul(X, W, bits, mode):
    """按PE的做法逐次乘加，每一步都把和限制在bits位以内。"""
    top = 1 << (bits - 1)
    acc = np.zeros((len(X), W.shape[1]), np.int64)
    over = np.zeros(acc.shape, bool)
    for k in range(X.shape[1]):
        acc += X[:, k:k+1] * W[k]
        over |= (acc < -top) | (acc >= top)
        acc = ((acc + top) % (2 * top) - top if mode == "回绕"
               else np.clip(acc, -top, top - 1))
    return acc, over


def run(x, params, bits, mode):
    W1, b1, W2, b2 = params
    h, n_over, n = x, 0, 0
    for W, b in ((W1, b1), (W2, b2)):
        qx, sx = quantize(np.maximum(h, 0), 8)
        qW, sW = quantize(W, 8)
        acc, over = matmul(qx, qW, bits, mode)
        n_over, n = n_over + over.sum(), n + over.size
        h = acc * np.float32(sx * sW) + b
    return h.argmax(1), n_over / n


if __name__ == "__main__":
    x, y, xt, yt = load_mnist()
    params = train(x, y)
    jobs = [(bits, mode) for bits in (32, 20, 19, 18, 17, 16)
            for mode in ("回绕", "饱和")]
    with ProcessPoolExecutor(4) as pool:    # 逐步模拟比较慢，分给4个进程
        results = [pool.submit(run, xt, params, *job) for job in jobs]
    print("累加器   溢出时   溢出过的累加   准确率")
    for (bits, mode), r in zip(jobs, results):
        out, rate = r.result()
        print(f"{bits:>4}位     {mode}{rate:>14.2%}"
              f"{(out == yt).mean():>11.2%}")
