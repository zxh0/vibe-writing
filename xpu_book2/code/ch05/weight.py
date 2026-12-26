# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""精确层的第二种阵列：权重留在格子里，输入往右传，部分和往下传。

计算Y = XW。第r行第c列的格子存着权重W[r, c]。
"""
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / "ch03"), str(CODE / "ch04")]
from pe import wrap
from systolic import IDLE, feeder


class Load(NamedTuple):
    """正在往下装的权重，hops是还要往下走几格。"""
    value: int = 0
    hops: int = -1              # 负数表示这里没有权重


class Cell:
    """乘法器和加法器不变，留在格子里的换成了权重。"""

    def __init__(self):
        self.weight = 0         # 正在使用的权重
        self.next = Load()      # 下一块权重，边算边装
        self.right = IDLE
        self.sum = 0            # 部分和，下一拍交给下面的格子

    def tick(self, a, above, load):
        if a.first:             # 新一块的第一个输入到了，换上新权重
            self.weight = self.next.value
        self.sum = wrap(above + a.value * self.weight, 32)
        self.right = a
        if load.hops >= 0:
            self.next = load
        elif self.next.hops > 0:    # 已经交给下面了，不再重复往下传
            self.next = Load()


class Array:
    def __init__(self, S):
        self.S = S
        self.cells = [[Cell() for _ in range(S)] for _ in range(S)]

    def tick(self, left, top):
        """一个时钟周期。返回最下面一行格子里的部分和。"""
        S, c = self.S, self.cells
        # 和第4章一样，先读出所有寄存器的旧值，再统一更新
        a = [[left[r] if j == 0 else c[r][j-1].right for j in range(S)]
             for r in range(S)]
        above = [[0 if r == 0 else c[r-1][j].sum for j in range(S)]
                 for r in range(S)]
        load = [[top[j] if r == 0 else self.passed(c[r-1][j].next)
                 for j in range(S)] for r in range(S)]
        for r in range(S):
            for j in range(S):
                c[r][j].tick(a[r][j], above[r][j], load[r][j])
        return [cell.sum for cell in c[-1]]

    @staticmethod
    def passed(w):
        return Load(w.value, w.hops - 1) if w.hops > 0 else Load()


def loader(blocks, S, interval):
    """每一块权重从最下面一行开始送，S拍装完；第j列晚j拍。"""
    def at(t, j):
        n, k = divmod(t - j, interval)
        if t < j or n >= len(blocks) or k >= S:
            return Load()
        return Load(int(blocks[n][S-1-k][j]), S - 1 - k)
    return lambda t: [at(t, j) for j in range(S)]


def matmul(X, W, S, trace=None):
    """用S×S的阵列计算XW，返回(结果, 总周期数)。"""
    (M, K), N = X.shape, W.shape[1]
    tiles = [(k, n) for k in range(0, K, S) for n in range(0, N, S)]

    def pad(t, rows):
        return np.pad(t, ((0, rows - t.shape[0]), (0, S - t.shape[1])))
    interval = max(M, S)
    left = feeder([pad(X[:, k:k+S], M) for k, _ in tiles], S, interval)
    top = loader([pad(W[k:k+S, n:n+S], S) for k, n in tiles], S, interval)

    array, Y = Array(S), np.zeros((M, N), np.int64)     # Y就是阵列外的累加器
    total = S + (len(tiles) - 1) * interval + M + 2 * (S - 1)
    for t in range(total):
        # 装第一块权重要S拍，所以输入从第S拍开始送
        bottom = array.tick(left(t - S) if t >= S else [IDLE] * S, top(t))
        for j, v in enumerate(bottom):
            n_tile, m = divmod(t - S - (S - 1) - j, interval)
            if 0 <= n_tile < len(tiles) and m < M:
                n = tiles[n_tile][1] + j
                if n < N:
                    Y[m, n] += v        # 不同的K块在这里累加起来
        if trace:
            trace(t, array)
    return Y, total


def show(t, array):
    def row(f):
        return "   ".join(" ".join(f"{f(c):>3}" for c in r)
                          for r in array.cells)
    print(f"第{t}拍  {row(lambda c: c.weight)}    {row(lambda c: c.sum)}")


if __name__ == "__main__":
    X, W = np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]])
    print("和第4章同样的2×2例子，每拍结束时的状态")
    print("       正在使用的权重      部分和")
    Y, t = matmul(X, W, 2, show)
    print(f"共{t}拍，结果 {Y.tolist()}")
