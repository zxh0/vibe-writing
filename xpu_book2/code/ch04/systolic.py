# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""模拟器的精确层：一个S×S的脉动阵列，逐格子、逐周期地模拟。

计算Y = XW。输入从左边进、往右传，权重从上边进、往下传，和留在格子里。
"""
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.append(str(Path(__file__).parents[1] / "ch03"))
from pe import PE


class Token(NamedTuple):
    """在导线上传递的东西：一个数，加上两个控制位。"""
    value: int = 0
    first: bool = False         # 一轮累加的第一个数：从零开始
    last: bool = False          # 一轮累加的最后一个数：加完就可以取走


IDLE = Token()


class Cell:
    """阵列里的一个格子：第3章的PE，加上往右、往下传递的寄存器。"""

    def __init__(self):
        self.pe = PE()
        self.right = self.down = IDLE
        self.out = 0            # 算完的和放在这里，等着排出去
        self.shifts = 0         # 还要往下送几次

    def tick(self, a, b):
        self.pe.tick(a.value, b.value, clear=a.first)
        self.right, self.down = a, b        # 下一拍邻居才能看到
        if a.last:
            self.out = self.pe.acc


class Array:
    def __init__(self, S):
        self.S = S
        self.cells = [[Cell() for _ in range(S)] for _ in range(S)]

    def tick(self, left, top):
        """一个时钟周期。返回每一列底部排出来的数，没有就是None。"""
        S, c = self.S, self.cells
        # 先读出所有寄存器的旧值，再统一更新，相当于同一个时钟沿
        a = [[left[i] if j == 0 else c[i][j-1].right for j in range(S)]
             for i in range(S)]
        b = [[top[j] if i == 0 else c[i-1][j].down for j in range(S)]
             for i in range(S)]
        bottom = [self.drain(j) for j in range(S)]
        for i in range(S):
            for j in range(S):
                c[i][j].tick(a[i][j], b[i][j])
        for j in range(S):
            if a[S-1][j].last:              # 最下面的格子算完，这一列开始排空
                for i in range(S):
                    c[i][j].shifts = i + 1
        return bottom

    def drain(self, j):
        """第j列的结果整体往下挪一格。"""
        col = [row[j] for row in self.cells]
        bottom = col[-1].out if col[-1].shifts else None
        for i in reversed(range(self.S)):
            if i > 0 and col[i-1].shifts:
                col[i].out = col[i-1].out
        for cell in col:
            cell.shifts = max(0, cell.shifts - 1)
        return bottom


def feeder(blocks, S, interval):
    """把一串K×S的数据块，按行错开，变成每拍送进S个入口的Token。"""
    K = len(blocks[0])

    def at(t, i):
        n, k = divmod(t - i, interval)      # 第i个入口晚i拍
        if t < i or n >= len(blocks) or k >= K:
            return IDLE
        return Token(int(blocks[n][k][i]), k == 0, k == K - 1)
    return lambda t: [at(t, i) for i in range(S)]


def matmul(X, W, S, trace=None):
    """用S×S的阵列计算XW，返回(结果, 总周期数)。"""
    (M, K), N = X.shape, W.shape[1]
    tiles = [(m, n) for m in range(0, M, S) for n in range(0, N, S)]

    def pad(t):                             # 不足S的部分补0
        return np.pad(t, ((0, 0), (0, S - t.shape[1])))
    interval = max(K, S)
    left = feeder([pad(X[m:m+S].T) for m, _ in tiles], S, interval)
    top = feeder([pad(W[:, n:n+S]) for _, n in tiles], S, interval)

    array, t = Array(S), 0
    got = [[] for _ in range(S)]            # 每一列依次排出来的数
    while min(map(len, got)) < S * len(tiles):
        for j, v in enumerate(array.tick(left(t), top(t))):
            if v is not None:
                got[j].append(v)
        if trace:
            trace(t, array)
        t += 1

    Y = np.zeros((M, N), np.int64)
    for n_tile, (m, n) in enumerate(tiles):
        block = np.array([col[n_tile*S:(n_tile+1)*S] for col in got]).T
        part = Y[m:m+S, n:n+S]              # 最先排出来的是最下面一行
        part[:] = block[::-1][:part.shape[0], :part.shape[1]]
    return Y, t


def show(t, array):
    print(f"第{t}拍  " + "   ".join(
        " ".join(f"{c.pe.acc:>4}" for c in row) for row in array.cells))


if __name__ == "__main__":
    X, W = np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]])
    print("2×2的例子，每拍结束时四个格子里的和（左边两个是第0行）")
    Y, t = matmul(X, W, 2, show)
    print(f"共{t}拍，结果 {Y.tolist()}\n")

    print("4×4阵列算4×4乘4×4，每拍有哪些格子在做有用的乘加")
    S = K = 4
    for t in range(K + 2 * (S - 1)):
        rows = ["".join("#" if 0 <= t - i - j < K else "." for j in range(S))
                for i in range(S)]
        n = sum(r.count("#") for r in rows)
        print(f"第{t}拍  {'  '.join(rows)}   {n:>2}个")

    print("\n随机矩阵，和NumPy比对")
    rng = np.random.default_rng(0)
    for S, M, K, N in [(4, 4, 4, 4), (4, 4, 100, 4), (4, 10, 7, 9),
                       (8, 1, 50, 30), (8, 20, 3, 17), (16, 40, 32, 40)]:
        X = rng.integers(-128, 128, (M, K))
        W = rng.integers(-128, 128, (K, N))
        Y, t = matmul(X, W, S)
        print(f"{S:>2}×{S:<2} 阵列  {M:>2}×{K:<3} 乘 {K:>3}×{N:<2}"
              f"{t:>6}拍  结果正确: {(Y == X @ W).all()}")
