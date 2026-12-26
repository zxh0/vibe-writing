# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""给阵列接上带宽有限的DRAM和一个Weight FIFO。

精确层：一个逐周期的控制器，驱动第5章的阵列；
估算层：一块权重一块权重地递推时间。两者用随机的小例子比对。
"""
import sys
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / "ch02"), str(CODE / "ch04"), str(CODE / "ch05")]
import weight
from systolic import IDLE, Token
from workloads import macs, workloads

CLOCK = 700e6


@dataclass
class Tile:
    """一块权重要做的事：从DRAM读进来，装进阵列，再流过rows行输入。"""
    rows: int
    dram: int               # 从DRAM读这一块要几拍，0表示数据已经在片上
    layer: int = 0          # 属于第几次矩阵乘法


@dataclass
class Result:
    cycles: int             # 总周期数
    active: int             # 有输入流进阵列的拍数
    wait: int               # 因为权重没到，阵列空等的拍数


def timeline(tiles, S, fifo=4):
    """估算层：依次推出每一块的各个时间点。"""
    dram = -10**9           # DRAM读完上一块的时间
    fetched = []            # 从DRAM读的每一块，离开FIFO的时间
    start = end = ready = wait = 0
    layer, prev = 0, None
    for t in tiles:
        if t.layer != layer:        # 上一层的结果全部流出，这一层才有输入
            ready, layer = end + 2 * (S - 1), t.layer
        if t.dram:
            slot = fetched[-fifo] if len(fetched) >= fifo else 0
            dram = max(dram, slot, 0) + t.dram      # FIFO有空位才能读
            arrive = dram
        else:
            arrive = ready          # 现算出来的“权重”，要等上一层算完
        begin = arrive if prev is None else max(arrive, prev)
        loaded = begin + S          # 备用寄存器空出来，就开始装下一块
        if t.dram:
            fetched.append(loaded)
        free = max(end, ready)      # 阵列最早什么时候能接着算
        start = max(free, loaded)
        wait += start - free
        prev, end = start, start + t.rows
    return Result(end + 2 * (S - 1), sum(t.rows for t in tiles), wait)


def simulate(X, W, S, dram, fifo):
    """精确层：逐周期地读DRAM、排队、装权重、送输入。返回(结果, 周期数)。"""
    (M, K), N = X.shape, W.shape[1]
    where = [(k, n) for k in range(0, K, S) for n in range(0, N, S)]

    def pad(a, rows):
        return np.pad(a, ((0, rows - a.shape[0]), (0, S - a.shape[1])))
    ws = [pad(W[k:k+S, n:n+S], S) for k, n in where]
    xs = [pad(X[:, k:k+S], M) for k, _ in where]

    array, Y = weight.Array(S), np.zeros((M, N), np.int64)
    reading, left_over = 0, dram    # DRAM正在读第几块，还差几拍
    queued = 0                      # 已经到达FIFO的块数
    loads, starts = [], []          # 每一块开始装、开始算的时间
    t = 0
    while len(starts) < len(ws) or t < starts[-1] + M + 2 * (S - 1):
        # 控制器：上一块开始计算，备用寄存器就空出来了
        i = len(loads)
        if i < len(ws) and queued > i and len(starts) >= i:
            loads.append(t)
        i = len(starts)
        if (i < len(loads) and t >= loads[i] + S
                and (i == 0 or t >= starts[-1] + M)):
            starts.append(t)
            if len(loads) == i + 1 < len(ws) and queued > i + 1:
                loads.append(t)
        # DRAM：FIFO里有空位才继续读，装完的块让出位置
        gone = sum(t >= at + S for at in loads)
        if reading < len(ws) and reading - gone < fifo:
            left_over -= 1
            if left_over == 0:
                reading, left_over, queued = reading + 1, dram, queued + 1
        # 数据通路：按上面定下的时间，把权重和输入错开送进去
        top = [weight.Load()] * S
        for j in range(S):
            for n, at in enumerate(loads):
                if 0 <= t - j - at < S:
                    r = S - 1 - (t - j - at)
                    top[j] = weight.Load(int(ws[n][r][j]), r)
        left = [IDLE] * S
        for r in range(S):
            for n, at in enumerate(starts):
                m = t - r - at
                if 0 <= m < M:
                    left[r] = Token(int(xs[n][m][r]), m == 0, m == M - 1)
        for j, v in enumerate(array.tick(left, top)):
            for n, at in enumerate(starts):
                m, col = t - at - (S - 1) - j, where[n][1] + j
                if 0 <= m < M and col < N:
                    Y[m, col] += v
        t += 1
    return Y, t


def attention(shape):
    """注意力里的两次矩阵乘法，权重是现算的，已经在片上。"""
    return shape in ((128, 64, 128), (128, 128, 64))


def to_tiles(shapes, S, bandwidth):
    """把一串矩阵乘法变成一串Tile。一块权重不管满不满，都按S×S读取。"""
    cost = ceil(S * S / (bandwidth / CLOCK))
    out = []
    for layer, (M, K, N) in enumerate(shapes):
        dram = 0 if attention((M, K, N)) else cost
        n = ceil(K / S) * ceil(N / S)
        out += [Tile(M, dram, layer)] * n
    return out


def score(shapes, S=256, bandwidth=34e9, fifo=4):
    """返回(Result, 达到峰值的百分比)。"""
    r = timeline(to_tiles(shapes, S, bandwidth), S, fifo)
    return r, macs(shapes) / (S * S * r.cycles)


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    same, n = 0, 200
    for _ in range(n):
        S, dram, fifo = (int(rng.integers(a, b))
                         for a, b in ((2, 7), (1, 40), (1, 5)))
        M, K, N = (int(v) for v in rng.integers(1, 25, 3))
        X = rng.integers(-128, 128, (M, K))
        W = rng.integers(-128, 128, (K, N))
        Y, t = simulate(X, W, S, dram, fifo)
        tiles = [Tile(M, dram)] * (ceil(K / S) * ceil(N / S))
        same += (Y == X @ W).all() and t == timeline(tiles, S, fifo).cycles
    print(f"{n}组随机的尺寸、带宽和FIFO深度，结果和周期数都一致的: {same}")
