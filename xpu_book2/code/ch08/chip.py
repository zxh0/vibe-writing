# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""带累加器和激活单元的芯片，能连续运行多层网络。

精确层run：逐周期驱动第5章的阵列、累加器和激活单元；
估算层timeline：逐块递推时间。两者用随机的小网络比对。
"""
import sys
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / "ch04"), str(CODE / "ch05")]
import weight
from activation import rescale
from systolic import IDLE, Token


@dataclass
class Layer:
    """一层网络：int8的权重，int32的偏置，缩放用的整数倍率。"""
    W: np.ndarray
    bias: np.ndarray
    m0: int
    shift: int
    zero: int = -128            # 输出的零点，-128就相当于ReLU


@dataclass
class Tile:
    """一块权重。连续几块组成一组，它们的部分和加在同一块累加器里。"""
    layer: int
    group: int
    row: int                    # 这一组从输入的第几行开始
    rows: int
    k: int
    n: int
    dram: int                   # 从DRAM读这一块要几拍
    first: bool                 # 组里的第一块：覆盖旧值，而不是累加
    last: bool                  # 组里的最后一块：加完就可以激活


def split(M, depth):
    """把M行输入尽量平均地分成几段，每段不超过depth行。"""
    cuts = np.linspace(0, M, ceil(M / depth) + 1).astype(int)
    return [(int(a), int(b - a)) for a, b in zip(cuts, cuts[1:])]


def schedule(shapes, S, depth, drams):
    """决定所有权重块的顺序：先换K，再换N，最后换输入的段。"""
    out, group = [], 0
    for layer, ((M, K, N), dram) in enumerate(zip(shapes, drams)):
        for row, rows in split(M, depth):
            for n in range(0, N, S):
                for k in range(0, K, S):
                    out.append(Tile(layer, group, row, rows, k, n, dram,
                                    k == 0, k + S >= K))
                group += 1
    return out


def timeline(tiles, S, fifo=4, halves=2):
    """估算层。返回(总周期数, 等权重, 等累加器, 等上一层)的拍数。"""
    dram, fetched, done = -10**9, [], []    # done：每一组激活完的时间
    end = ready = act = layer = 0
    prev, waits = None, [0, 0, 0]
    for t in tiles:
        if t.layer != layer:                # 上一层的结果全部写回，才能开始
            ready, layer = act + S - 1, t.layer
        if t.dram:
            slot = fetched[-fifo] if len(fetched) >= fifo else 0
            dram = max(dram, slot, 0) + t.dram
            arrive = dram
        else:
            arrive = ready
        loaded = (arrive if prev is None else max(arrive, prev)) + S
        if t.dram:
            fetched.append(loaded)
        room = 0                            # 累加器什么时候腾出地方
        if t.first and t.group >= halves:   # 第一个和S-1拍后才到底部
            room = done[t.group-halves] - (S - 1)
        a = max(end, ready)
        b = max(a, room)
        prev = max(b, loaded)
        waits = [waits[0] + prev - b, waits[1] + b - a,
                 waits[2] + max(0, ready - end)]
        end = prev + t.rows
        if t.last:                          # 激活单元一次处理一组
            act = max(act, end + S - 1) + t.rows
            done.append(act)
    return act + S - 1, *waits


def run(X, layers, S, dram, fifo=4, half=8, halves=2):
    """精确层。X是int8输入，返回(最后一层的int8输出, 周期数)。"""
    shapes, M = [], len(X)
    for L in layers:
        shapes.append((M, *L.W.shape))
    tiles = schedule(shapes, S, half, [dram] * len(layers))

    def pad(a, rows, cols):
        return np.pad(a, ((0, rows - a.shape[0]), (0, cols - a.shape[1])))
    ws = [pad(layers[t.layer].W[t.k:t.k+S, t.n:t.n+S], S, S) for t in tiles]
    # Unified Buffer：第0块是输入，后面依次是每一层的输出，先填上错误的值
    ub = [pad(X, M, X.shape[1] + S)]
    ub += [np.full((M, N + S), 99) for _, _, N in shapes]

    array = weight.Array(S)
    acc = np.full((halves, half, S), 12345, np.int64)       # 累加器
    loads, starts, acts = [], [], []        # acts：(开始时间, 这一组的Tile)
    reading, left_over, queued, act_end, t = 0, dram, 0, 0, 0
    while len(starts) < len(tiles) or t < act_end + S - 1:
        # 控制器：先看能不能开始计算下一块，再看能不能装下一块权重
        i = len(starts)
        if i < len(loads) and t >= loads[i] + S:
            now, ok = tiles[i], True
            if i > 0:
                ok = t >= starts[-1] + tiles[i-1].rows
                if now.layer != tiles[i-1].layer:
                    ok = ok and t >= act_end + S - 1
            if now.first and now.group >= halves:
                at, old = acts[now.group - halves]
                ok = ok and t >= at + old.rows - (S - 1)
            if ok:
                starts.append(t)
                if now.last:
                    at = max(act_end, t + now.rows + S - 1)
                    acts.append((at, now))
                    act_end = at + now.rows
        i = len(loads)
        if i < len(tiles) and queued > i and len(starts) >= i:
            loads.append(t)
        # DRAM和Weight FIFO，同第7章
        gone = sum(t >= at + S for at in loads)
        if reading < len(tiles) and reading - gone < fifo:
            left_over -= 1
            if left_over == 0:
                reading, left_over, queued = reading + 1, dram, queued + 1
        # 激活单元：每拍从每一列的累加器里读一个数，第j列晚j拍
        for at, tile in acts:
            L = layers[tile.layer]
            for j in range(S):
                m, col = t - at - j, tile.n + j
                if 0 <= m < tile.rows and col < L.W.shape[1]:
                    ub[tile.layer+1][tile.row+m, col] = rescale(
                        acc[tile.group % halves, m, j],
                        L.bias[col], L.m0, L.shift, L.zero)
        # 阵列的两个入口
        top, left = [weight.Load()] * S, [IDLE] * S
        for n in range(max(0, len(loads) - 3), len(loads)):
            for j in range(S):
                r = S - 1 - (t - j - loads[n])
                if 0 <= r < S:
                    top[j] = weight.Load(int(ws[n][r][j]), r)
        live = [n for n, at in enumerate(starts)
                if t < at + tiles[n].rows + 2 * S]
        for n in live:
            tile = tiles[n]
            for r in range(S):
                m = t - r - starts[n]
                if 0 <= m < tile.rows:
                    K = layers[tile.layer].W.shape[0]
                    v = ub[tile.layer][tile.row+m, tile.k+r]
                    left[r] = Token(int(v) if tile.k + r < K else 0,
                                    m == 0, m == tile.rows - 1)
        # 累加器：每一列每拍收下一个部分和
        for j, v in enumerate(array.tick(left, top)):
            for n in live:
                tile = tiles[n]
                m = t - starts[n] - (S - 1) - j
                if 0 <= m < tile.rows:
                    old = 0 if tile.first else acc[tile.group % halves, m, j]
                    acc[tile.group % halves, m, j] = old + v
        t += 1
    return ub[-1][:, :-S], t


def reference(X, layers):
    for L in layers:
        X = rescale(X.astype(np.int64) @ L.W, L.bias, L.m0, L.shift, L.zero)
    return X


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    right = same = 0
    n = 200
    for _ in range(n):
        S, dram, fifo, half, halves = (int(rng.integers(a, b)) for a, b in (
            (2, 6), (1, 30), (1, 5), (2, 12), (1, 3)))
        M, *dims = (int(v) for v in rng.integers(1, 16, rng.integers(3, 5)))
        layers = [Layer(rng.integers(-127, 128, (a, b)),
                        rng.integers(-999, 999, b), 181, 16)
                  for a, b in zip(dims, dims[1:])]
        X = rng.integers(-128, 128, (M, dims[0]))
        Y, t = run(X, layers, S, dram, fifo, half, halves)
        shapes = [(M, *L.W.shape) for L in layers]
        tiles = schedule(shapes, S, half, [dram] * len(layers))
        right += (Y == reference(X, layers)).all()
        same += t == timeline(tiles, S, fifo, halves)[0]
    print(f"{n}个随机的小网络，结果和NumPy一致的: {right}，"
          f"周期数和公式一致的: {same}")
