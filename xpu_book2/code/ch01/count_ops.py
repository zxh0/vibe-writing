# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""跑四种网络的前向，数一数矩阵乘法占多少运算、占多少数据读写。

口径：
- 一次乘加记作2次运算；加、减、乘、除、比较，以及exp、tanh这类函数，都记作1次。
- 数据量按元素个数算，每个算子把输入读一遍、把输出写一遍，不考虑融合和缓存。
"""
import numpy as np

rng = np.random.default_rng(0)


def rand(*shape):
    return rng.standard_normal(shape, dtype=np.float32) * 0.05


class Counter:
    def __init__(self):
        self.ops = {"matmul": 0, "other": 0}
        self.data = {"matmul": 0, "other": 0}

    def matmul(self, A, B):
        C = A @ B
        self.ops["matmul"] += 2 * C.size * A.shape[-1]
        self.data["matmul"] += A.size + B.size + C.size
        return C

    def conv3x3(self, x, W):
        """3×3卷积，四周补0。用im2col改写成矩阵乘法，读写量按原图算。"""
        C, H, L = x.shape
        p = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        cols = [p[:, i:i+H, j:j+L] for i in range(3) for j in range(3)]
        X = np.stack(cols, axis=1).reshape(C * 9, H * L)
        Y = W @ X
        self.ops["matmul"] += 2 * Y.size * X.shape[0]
        self.data["matmul"] += x.size + W.size + Y.size
        return Y.reshape(-1, H, L)

    def other(self, y, n_ops, *inputs):
        """记一个非矩阵乘法的算子：n_ops是总运算次数，y是算好的输出。"""
        self.ops["other"] += n_ops
        self.data["other"] += sum(np.size(x) for x in inputs) + y.size
        return y

    def add(self, a, b):
        y = a + b
        return self.other(y, y.size, a, b)

    def mul(self, a, b):
        y = a * b
        return self.other(y, y.size, a, b)

    def func(self, f, x):
        return self.other(f(x), x.size, x)

    def softmax(self, x):
        e = np.exp(x)
        return self.other(e / e.sum(-1, keepdims=True), 3 * x.size, x)

    def layernorm(self, x, g, b):
        """减均值、除以标准差、缩放、平移，每个元素约7次运算。"""
        z = (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-5)
        return self.other(z * g + b, 7 * x.size, x, g, b)


def relu(x):
    return np.maximum(x, 0)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.798 * (x + 0.0447 * x**3)))


def mlp(c):
    """两层MLP，784 -> 512 -> 10，一个输入。"""
    x = rand(1, 784)
    h = c.func(relu, c.add(c.matmul(x, rand(784, 512)), rand(512)))
    return c.add(c.matmul(h, rand(512, 10)), rand(10))


def resnet_block(c):
    """ResNet的基本块，64通道，56×56的特征图。"""
    x = y = rand(64, 56, 56)
    for i in range(2):
        y = c.conv3x3(y, rand(64, 64 * 9))
        y = c.add(c.mul(y, rand(64, 1, 1)), rand(64, 1, 1))  # 批归一化
        if i == 1:
            y = c.add(y, x)                                  # 残差连接
        y = c.func(relu, y)
    return y


def lstm_step(c, d=1024):
    """LSTM的一个时间步，隐藏层1024维。"""
    x, h, s = rand(1, d), rand(1, d), rand(1, d)
    z = c.matmul(np.concatenate([x, h], axis=1), rand(2 * d, 4 * d))
    f, i, o, g = np.split(c.add(z, rand(4 * d)), 4, axis=1)
    f, i, o = (c.func(sigmoid, t) for t in (f, i, o))
    s = c.add(c.mul(f, s), c.mul(i, c.func(np.tanh, g)))
    return c.mul(o, c.func(np.tanh, s))


def transformer_layer(c, T=128, d=768, H=12):
    """GPT-2 small的一层，128个词元。"""
    x = rand(T, d)
    split = lambda t: t.reshape(T, H, d // H).transpose(1, 0, 2)
    n = c.layernorm(x, rand(d), rand(d))
    Q, K, V = (split(c.add(c.matmul(n, rand(d, d)), rand(d)))
               for _ in range(3))
    before = c.ops["matmul"]
    S = c.matmul(Q, K.transpose(0, 2, 1))
    P = c.softmax(c.add(c.mul(S, np.float32(0.125)), np.zeros((T, T))))
    A = c.matmul(P, V)
    c.dynamic = c.ops["matmul"] - before
    A = A.transpose(1, 0, 2).reshape(T, d)
    x = c.add(x, c.add(c.matmul(A, rand(d, d)), rand(d)))
    n = c.layernorm(x, rand(d), rand(d))
    h = c.func(gelu, c.add(c.matmul(n, rand(d, 4 * d)), rand(4 * d)))
    return c.add(x, c.add(c.matmul(h, rand(4 * d, d)), rand(d)))


MODELS = [("MLP", mlp), ("ResNet block", resnet_block),
          ("LSTM step", lstm_step), ("Transformer", transformer_layer)]


def count_all():
    result = []
    for name, f in MODELS:
        c = Counter()
        f(c)
        result.append((name, c))
    return result


if __name__ == "__main__":
    print(f"{'model':<14}{'matmul ops':>14}{'other ops':>12}"
          f"{'ops %':>8}{'data %':>8}")
    for name, c in count_all():
        ops = c.ops["matmul"] / sum(c.ops.values())
        data = c.data["matmul"] / sum(c.data.values())
        print(f"{name:<14}{c.ops['matmul']:>14,}{c.ops['other']:>12,}"
              f"{ops:>8.2%}{data:>8.1%}")
    print(f"\nTransformer里没有固定权重的矩阵乘法: "
          f"{c.dynamic:,} ({c.dynamic / c.ops['matmul']:.1%})")
