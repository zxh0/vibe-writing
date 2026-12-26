# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""用im2col把卷积改写成矩阵乘法，并与直接计算的结果对比。"""
import numpy as np


def conv_direct(x, W):
    """直接按定义算：卷积核在图上滑动，每个位置做一次点积。"""
    C_in, H, L = x.shape
    C_out, _, k, _ = W.shape
    y = np.zeros((C_out, H - k + 1, L - k + 1), dtype=x.dtype)
    for c in range(C_out):
        for i in range(H - k + 1):
            for j in range(L - k + 1):
                y[c, i, j] = np.sum(x[:, i:i+k, j:j+k] * W[c])
    return y


def im2col(x, k):
    """把每个滑动窗口拉平成一行，P个位置就是P行。"""
    _, H, L = x.shape
    rows = [x[:, i:i+k, j:j+k].ravel()
            for i in range(H - k + 1) for j in range(L - k + 1)]
    return np.stack(rows)


def conv_matmul(x, W):
    """展开以后，卷积就是一次矩阵乘法。"""
    C_out, _, k, _ = W.shape
    X = im2col(x, k)               # (P, C_in*k*k)
    Y = X @ W.reshape(C_out, -1).T  # (P, C_out)
    side = x.shape[1] - k + 1
    return Y.T.reshape(C_out, side, -1)


if __name__ == "__main__":
    x = np.arange(9).reshape(1, 3, 3)
    W = np.array([[[[1, 0], [0, 2]]]])
    print("输入图像:\n", x[0])
    print("卷积核:\n", W[0, 0])
    print("im2col之后:\n", im2col(x, 2))
    print("拉平的卷积核:", W.ravel())
    print("矩阵乘法的结果:", (im2col(x, 2) @ W.ravel()))
    print("直接卷积的结果:", conv_direct(x, W).ravel())

    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, 32, 32))
    W = rng.standard_normal((8, 16, 3, 3))
    diff = np.abs(conv_direct(x, W) - conv_matmul(x, W)).max()
    print(f"16通道32×32的随机图像，最大差异: {diff:.1e}")
