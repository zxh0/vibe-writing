# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""控制单元：指令按顺序发给四个部件，各部件自己排队执行。

生成程序generate；估算层timeline；精确层run。
"""
import sys
from math import ceil
from pathlib import Path

import numpy as np

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / f"ch0{n}") for n in (4, 5, 8)]
import weight
from activation import rescale
from chip import Layer, reference, split
from isa import WORDS, Inst
from systolic import IDLE, Token

ADD, HOST = WORDS["add"], WORDS["host"]


def generate(shapes, S, half, io=True):
    """把一串矩阵乘法翻译成指令。输入和输出在Unified Buffer里都按列切块。"""
    out, tile, cfg, group, base = [], 0, 0, 0, 0
    M, K, _ = shapes[0]
    if io:
        out += [Inst("READ_HOST", rows=ceil(K / S) * M), Inst("SYNC")]
    for layer, (M, K, N) in enumerate(shapes):
        if layer:
            out.append(Inst("SYNC"))        # 等上一层的输出全部写回
        blocks, top = ceil(K / S), ceil(N / S)
        result = base + blocks * M          # 输出紧接着放在输入后面
        for row, rows in split(M, half):
            for n in range(top):
                acc = group % 2 * half      # 两半累加器轮流使用
                for k in range(blocks):
                    out.append(Inst("READ_WEIGHTS", tile=tile + k * top + n))
                    out.append(Inst("MATMUL", ub=base + k * M + row, acc=acc,
                                    rows=rows, flags=ADD if k else 0))
                out.append(Inst("ACTIVATE", acc=acc, rows=rows,
                                ub=result + n * M + row, cfg=cfg + n))
                group += 1
        base, tile, cfg = result, tile + blocks * top, cfg + top
    if io:
        out += [Inst("SYNC", flags=HOST),
                Inst("WRITE_HOST", ub=base, rows=top * M)]
    return out + [Inst("HALT")]


def timeline(program, S, dram, half, fifo=4, host=0, mode="重叠"):
    """估算层：按程序顺序，推出每条指令的(开始, 结束)。

    dram是读一块权重的拍数，也可以是以块号为参数的函数，返回0表示权重
    是上一层刚算出来的，已经在片上。mode决定下一条指令什么时候能发出去：
    重叠时每拍一条，其他方式要等前面的指令。
    """
    cost = dram if callable(dram) else lambda tile: dram
    times, arrive, fetched = [], [], []     # arrive：每一块什么时候可用
    issue = 0                               # 这条指令什么时候发到部件
    weights = -10**9                        # 各个部件什么时候空闲
    matrix = act = link = written = 0
    used, load_from = 0, 0                  # 用掉了几块，何时能装下一块
    acc_ready, acc_free = [0, 0], [0, 0]    # 两半累加器：加完了，取走了
    for p in program:
        h = p.acc // half
        if p.op == "READ_WEIGHTS":
            slot = fetched[-fifo] if len(fetched) >= fifo else 0
            if cost(p.tile):
                a = max(weights, slot, issue)
                b = weights = a + cost(p.tile)
            else:
                a = b = max(issue, written)
            arrive.append((b, cost(p.tile) > 0))
        elif p.op == "MATMUL":
            came, queued = arrive[used]
            loaded, used = max(came, load_from) + S, used + 1
            if queued:                      # 装完以后，在FIFO里让出位置
                fetched.append(loaded)
            a = max(matrix, loaded, issue)
            if not p.flags & ADD:
                a = max(a, acc_free[h] - (S - 1))
            load_from, matrix = a, a + p.rows
            acc_ready[h] = matrix + S - 1
            b = matrix + 2 * (S - 1)
        elif p.op == "ACTIVATE":
            a = max(act, acc_ready[h], issue)
            act = acc_free[h] = a + p.rows
            b = written = act + S - 1
        elif p.op in ("READ_HOST", "WRITE_HOST"):
            a = max(link, issue)
            b = link = a + p.rows * host
            if p.op == "READ_HOST":
                written = max(written, b)
        elif p.op == "SYNC":
            a = max(link if p.flags & HOST else matrix, issue)
            b = max(a, written)             # 等前面的写入全部完成
            if p.flags & HOST:
                link = b
            else:
                matrix = b
        else:
            a = b = max([issue] + [e for _, e in times])
        times.append((a, b))
        issue += 1
        if mode == "逐条" or mode == "读权重时停住" and p.op == "READ_WEIGHTS":
            issue = max(issue, b)
    return times


def run(program, X, layers, S, dram, half, fifo=4, host=1):
    """精确层：逐周期执行程序，返回(WRITE_HOST送出的行, 总周期数)。"""
    def tile_of(W):
        W = np.pad(W, [(0, -n % S) for n in W.shape])
        return [W[k:k+S, n:n+S] for k in range(0, W.shape[0], S)
                for n in range(0, W.shape[1], S)]
    memory = [t for L in layers for t in tile_of(L.W)]
    config = [(np.pad(L.bias[n:n+S], (0, max(0, n + S - len(L.bias)))),
               L.m0, L.shift, L.zero)
              for L in layers for n in range(0, len(L.bias), S)]
    X = np.pad(X, ((0, 0), (0, -X.shape[1] % S)))
    outside = np.concatenate(np.split(X, X.shape[1] // S, axis=1))
    size = max(p.ub + p.rows for p in program)
    ub = np.full((size, S), 99)             # 先填上错误的值
    acc = np.full((2 * half, S), 12345, np.int64)
    array, sent, t = weight.Array(S), {}, 0

    begin, end = {}, {}                     # 每条指令实际的开始和结束时间
    queue = {u: [] for u in ("权重", "阵列", "激活", "主机")}
    unit = {"READ_WEIGHTS": "权重", "MATMUL": "阵列", "ACTIVATE": "激活",
            "READ_HOST": "主机", "WRITE_HOST": "主机"}
    reads = [i for i, p in enumerate(program) if p.op == "READ_WEIGHTS"]
    muls = [i for i, p in enumerate(program) if p.op == "MATMUL"]
    loads, free = [], dict.fromkeys(queue, 0)

    def before(i, *ops):
        """第i条之前，这几种指令的编号。"""
        return [j for j in range(i) if program[j].op in ops]

    def written(i):
        return all(end.get(j, 10**9) <= t
                   for j in before(i, "ACTIVATE", "READ_HOST"))

    def ready(i):
        """部件队列里最前面的指令，这一拍能不能开始。"""
        p = program[i]
        if p.op == "READ_WEIGHTS":
            return len([j for j in reads if j < i]) - sum(
                t >= at + S for at in loads) < fifo
        if p.op == "SYNC":
            return written(i)
        if p.op == "MATMUL":
            n = muls.index(i)
            old = [j for j in before(i, "ACTIVATE")
                   if program[j].acc // half == p.acc // half]
            return (n < len(loads) and t >= loads[n] + S and (
                p.flags & ADD or not old
                or old[-1] in end and t >= end[old[-1]] - 2 * (S - 1)))
        return True

    while True:
        if t < len(program):                # 每拍发一条指令，进各自的队列
            p = program[t]
            if p.op == "SYNC":
                queue["主机" if p.flags & HOST else "阵列"].append(t)
            elif p.op != "HALT":
                queue[unit[p.op]].append(t)
        for u in ("权重", "阵列", "主机"):
            while queue[u] and t >= free[u] and ready(queue[u][0]):
                i = queue[u].pop(0)
                p, begin[i] = program[i], t
                cost = {"READ_WEIGHTS": dram, "SYNC": 0,
                        "MATMUL": p.rows}.get(p.op, p.rows * host)
                free[u] = t + cost
                end[i] = free[u] + (2 * (S - 1) if p.op == "MATMUL" else 0)
        # 激活：前面写同一半累加器的乘法都已开始，就能排定时间
        while queue["激活"]:
            i = queue["激活"][0]
            p = program[i]
            same = [j for j in before(i, "MATMUL")
                    if program[j].acc // half == p.acc // half]
            if not all(j in end for j in same):
                break
            queue["激活"].pop(0)
            begin[i] = max(t, free["激活"], end[same[-1]] - (S - 1))
            free["激活"] = begin[i] + p.rows
            end[i] = free["激活"] + S - 1
        n = len(loads)                      # 备用寄存器空了，就装下一块
        if (n < len(reads) and end.get(reads[n], 10**9) <= t
                and (n == 0 or muls[n-1] in begin)):
            loads.append(t)
        # 最后一条HALT：已经发出，并且前面的指令全部完成
        if t >= len(program) - 1 and len(end) == len(program) - 1:
            if max(end.values()) <= t:
                return np.array([sent[m] for m in sorted(sent)]), t

        # 数据通路：每条正在执行的指令，搬动这一拍的数据
        top, left = [weight.Load()] * S, [IDLE] * S
        for n in range(max(0, len(loads) - 3), len(loads)):
            for j in range(S):
                r = S - 1 - (t - j - loads[n])
                if 0 <= r < S:
                    w = memory[program[reads[n]].tile][r][j]
                    top[j] = weight.Load(int(w), r)
        live = [i for i in begin if begin[i] <= t <= end[i]]
        for i in live:
            p, dt = program[i], t - begin[i]
            for j in range(S):
                m = dt - j
                if not 0 <= m < p.rows:
                    continue
                if p.op == "ACTIVATE":
                    bias, m0, shift, zero = config[p.cfg]
                    ub[p.ub+m, j] = rescale(acc[p.acc+m, j], bias[j],
                                            m0, shift, zero)
                if p.op == "MATMUL":
                    left[j] = Token(int(ub[p.ub+m, j]), m == 0,
                                    m == p.rows - 1)
            m, late = divmod(dt, host)
            if p.op == "READ_HOST" and m < p.rows and late == host - 1:
                ub[p.ub+m] = outside[m]
            if p.op == "WRITE_HOST" and m < p.rows and late == 0:
                sent[m] = ub[p.ub+m].copy()
        for j, v in enumerate(array.tick(left, top)):
            for i in live:
                p = program[i]
                m = t - begin[i] - (S - 1) - j
                if p.op == "MATMUL" and 0 <= m < p.rows:
                    old = acc[p.acc+m, j] if p.flags & ADD else 0
                    acc[p.acc+m, j] = old + v
        t += 1


def gather(rows, M, N):
    """把按列切块存放的输出拼回M×N的矩阵。"""
    return np.concatenate(np.split(rows, len(rows) // M), axis=1)[:, :N]


if __name__ == "__main__":
    rng = np.random.default_rng(9)
    n, right, same, broken = 200, 0, 0, 0
    for _ in range(n):
        S, dram, fifo, half, host = (int(rng.integers(a, b)) for a, b in (
            (2, 6), (1, 30), (1, 5), (2, 12), (1, 4)))
        M, *dims = (int(v) for v in rng.integers(1, 16, rng.integers(3, 5)))
        layers = [Layer(rng.integers(-127, 128, (a, b)),
                        rng.integers(-999, 999, b), 181, 16)
                  for a, b in zip(dims, dims[1:])]
        X = rng.integers(-128, 128, (M, dims[0]))
        shapes = [(M, *L.W.shape) for L in layers]
        program = generate(shapes, S, half)
        rows, t = run(program, X, layers, S, dram, half, fifo, host)
        ref = reference(X, layers)
        right += (gather(rows, M, dims[-1]) == ref).all()
        same += t == timeline(program, S, dram, half, fifo, host)[-1][1]
        # 去掉所有SYNC再运行一次
        rows, _ = run([p for p in program if p.op != "SYNC"],
                      X, layers, S, dram, half, fifo, host)
        broken += (gather(rows, M, dims[-1]) != ref).any()
    print(f"{n}个随机的小网络，结果正确的: {right}，"
          f"周期数和公式一致的: {same}")
    print(f"去掉SYNC再运行，结果出错的: {broken}")
