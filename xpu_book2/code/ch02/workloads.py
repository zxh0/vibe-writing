# /// script
# requires-python = ">=3.10"
# ///
"""全书的基准负载：每个负载是一串矩阵乘法 (M, K, N)，后面各章都用这一份。

M是输入的行数，K是中间维度，N是输出的列数。四个网络的尺寸和第1章相同。
"""


def workloads(batch=1):
    d, h, T = 768, 12, 128
    return {
        "square-256": [(256, 256, 256)],
        "square-1024": [(1024, 1024, 1024)],
        "MLP": [(batch, 784, 512), (batch, 512, 10)],
        "CNN": [(batch * 56 * 56, 64 * 9, 64)] * 2,
        "LSTM": [(batch, 2048, 4096)],
        "Transformer": [(batch * T, d, d)] * 3
        + [(T, d // h, T), (T, T, d // h)] * (h * batch)
        + [(batch * T, d, d), (batch * T, d, 4 * d), (batch * T, 4 * d, d)],
    }


def macs(shapes):
    return sum(m * k * n for m, k, n in shapes)


if __name__ == "__main__":
    print(f"{'workload':<14}{'matmuls':>8}{'MACs (batch=1)':>18}"
          f"{'MACs (batch=64)':>18}")
    one, many = workloads(1), workloads(64)
    for name in one:
        print(f"{name:<14}{len(one[name]):>8}{macs(one[name]):>18,}"
              f"{macs(many[name]):>18,}")
