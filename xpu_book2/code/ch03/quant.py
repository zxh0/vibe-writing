# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""量化一次矩阵乘法：对称与非对称，零点怎样处理，scale怎样用整数乘法完成。"""
import numpy as np


def symmetric(t, bits=8):
    """零点固定为0，用绝对值的最大值定scale。"""
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(t).max() / qmax
    return np.clip(np.round(t / s), -qmax, qmax).astype(np.int32), s, 0


def asymmetric(t, bits=8):
    """把[最小值, 最大值]铺满整个整数范围，实数0对应整数z。"""
    lo, hi = min(t.min(), 0), max(t.max(), 0)
    qmin, qmax = -2 ** (bits - 1), 2 ** (bits - 1) - 1
    s = (hi - lo) / (qmax - qmin)
    z = int(round(qmin - lo / s))
    return np.clip(np.round(t / s) + z, qmin, qmax).astype(np.int32), s, z


def matmul(X, W, quant_x, bits=8):
    """输入用quant_x量化，权重总是对称量化，返回还原成实数的结果。"""
    qx, sx, zx = quant_x(X, bits)
    qw, sw, _ = symmetric(W, bits)
    acc = qx @ qw                       # 阵列只做这一步
    acc = acc - zx * qw.sum(0)          # 零点的修正，权重固定时可以预先算好
    return acc * (sx * sw)


def fixed_point(m, bits=31):
    """把小于1的实数m写成 m0 / 2**shift，m0是一个整数。"""
    shift = bits - int(np.ceil(np.log2(m)))
    return int(round(m * 2 ** shift)), shift


def error(Y, ref):
    return np.linalg.norm(Y - ref) / np.linalg.norm(ref)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    W = rng.standard_normal((256, 256)) * 0.05
    noise = rng.standard_normal((64, 256))
    inputs = {"有正有负": noise, "ReLU之后": np.maximum(noise, 0)}

    print("相对误差      int8对称   int8非对称   int4对称   int4非对称")
    for name, X in inputs.items():
        e = [error(matmul(X, W, q, b), X @ W)
             for b in (8, 4) for q in (symmetric, asymmetric)]
        print(f"{name}{e[0]:>14.2%}{e[1]:>13.2%}{e[2]:>11.2%}{e[3]:>13.2%}")

    X = inputs["ReLU之后"]
    qx, sx, _ = symmetric(X)
    qw, sw, _ = symmetric(W)
    acc = qx @ qw
    sy = np.abs(X @ W).max() / 127      # 输出的scale，实际中靠校准得到
    m = sx * sw / sy
    m0, shift = fixed_point(m)
    by_float = np.clip(np.round(acc * m), -128, 127)
    half = 1 << (shift - 1)
    by_int = np.clip((acc.astype(object) * m0 + half) >> shift, -128, 127)
    print(f"\n累加值的范围: {acc.min():,} 到 {acc.max():,}")
    print(f"实数倍率 {m:.6f} = {m0:,} / 2^{shift}")
    print(f"{acc.size:,}个输出里，整数算法与浮点算法不同的: "
          f"{int((by_float != by_int).sum())}")
