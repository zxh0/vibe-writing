"""第十二章 · Chinchilla：同样的算力，模型多大、数据多少最划算

Chinchilla论文把loss拟合成参数量N和词元数D的函数：

    L(N, D) = E + A / N^α + B / D^β

E是数据本身的熵，模型再大、数据再多也降不下去；后两项分别是模型
太小、数据太少带来的损失。算力 C ≈ 6ND 固定时，求L最小的N，有现成
的公式：

    N_opt = G · (C/6)^(β/(α+β))，  G = (αA / (βB))^(1/(α+β))

常数用Besiroglu等人复现时重新拟合的那一组：原论文第三种方法给的
常数有误，算出的最优比例和论文自己的结论对不上。这一组在Chinchilla
的算力下给出70B参数、1.4T词元，正是Chinchilla本身。

注意：loss是在他们的数据、他们的分词器上量的，和我们的loss不能直接比，
只看趋势和比例。

运行（一瞬间）：
    cd code
    uv run python book/ch12/chinchilla.py
"""

E, A, B, ALPHA, BETA = 1.8172, 482.01, 2085.43, 0.3478, 0.3658


def loss(n, d):
    return E + A / n ** ALPHA + B / d ** BETA


def optimal(c):
    """算力c（浮点运算次数）下最划算的(N, D)。"""
    g = (ALPHA * A / (BETA * B)) ** (1 / (ALPHA + BETA))
    n = g * (c / 6) ** (BETA / (ALPHA + BETA))
    return n, c / 6 / n


def rjust(s, n):
    """按显示宽度右对齐：一个汉字占两格。"""
    w = sum(2 if ord(c) > 0x2e80 else 1 for c in s)
    return " " * (n - w) + s


def fmt(x):
    for unit, v in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if x >= v:
            return f"{x / v:.3g}{unit}"
    return f"{x:.3g}"


def main():
    print("一、算力固定，最划算的模型和数据")
    print(rjust("算力C", 10) + rjust("参数N", 10) + rjust("词元D", 10)
          + rjust("D/N", 8) + rjust("loss", 8))
    for c in [8.0e16, 1e19, 1e21, 5.76e23, 1e25]:
        n, d = optimal(c)
        print(f"{c:>10.1e}{fmt(n):>10}{fmt(d):>10}{d / n:>8.1f}"
              f"{loss(n, d):>8.3f}")

    n = 135e6
    print(f"\n二、模型固定在{fmt(n)}参数，一直加数据")
    print(rjust("词元D", 10) + rjust("D/N", 8) + rjust("loss", 8)
          + "   同样算力下最划算的模型" + rjust("loss", 8))
    for d in [20 * n, 1e11, 6e11, 2e12]:
        c = 6 * n * d
        n2, d2 = optimal(c)
        print(f"{fmt(d):>10}{d / n:>8.0f}{loss(n, d):>8.3f}   "
              f"{fmt(n2):>6}参数，{fmt(d2):>6}词元{loss(n2, d2):>9.3f}")


if __name__ == "__main__":
    main()
