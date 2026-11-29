"""第十二章 · 训一次要多久：按6ND估算

一次训练的浮点运算次数约是 6ND（N个参数、D个词元：前向2ND，反向4ND）。
除以每张卡每秒实际做的运算次数，就是要用多少“卡时”。实际做的是峰值
乘上利用率（MFU）：

    T4     fp16峰值65 TFLOPS，第六章我们的小模型只用上了约10%
    A100   bf16峰值312 TFLOPS，大模型训练一般能用上40%左右
    H100   bf16峰值989 TFLOPS（不算稀疏），同样按40%

运行（一瞬间）：
    cd code
    uv run python book/ch12/cost.py
"""

GPUS = [("T4", 65e12, 0.10), ("A100", 312e12, 0.40), ("H100", 989e12, 0.40)]

RUNS = [("本书第六章", 26.7e6, 0.5e9),
        ("1.24B，Chinchilla的20倍", 1.24e9, 24.8e9),
        ("SmolLM2-135M", 135e6, 2e12),
        ("Llama 3.2 1B", 1.24e9, 9e12),
        ("SmolLM2-1.7B", 1.7e9, 11e12)]


def width(s):
    return sum(2 if ord(c) > 0x2e80 else 1 for c in s)


def hours(h):
    if h < 1:
        return f"{h * 60:.0f}分钟"
    if h < 1e4:
        return f"{h:,.0f}"
    return f"{h / 1e4:,.0f}万"


def rjust(s, n):
    return " " * (n - width(s)) + s


def main():
    print(" " * 24 + rjust("6ND", 10)
          + "".join(rjust(f"{name}卡时", 12) for name, _, _ in GPUS))
    for label, n, d in RUNS:
        c = 6 * n * d
        cells = "".join(rjust(hours(c / (peak * mfu) / 3600), 12)
                        for _, peak, mfu in GPUS)
        print(label + " " * (24 - width(label)) + f"{c:>10.1e}" + cells)


if __name__ == "__main__":
    main()
