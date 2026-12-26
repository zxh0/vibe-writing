# /// script
# requires-python = ">=3.10"
# ///
"""用逻辑门搭一个n位无符号阵列乘法器，数一数用了多少门，延迟有多长。

每根导线是一个(值, 延迟)对，延迟的单位是“经过了几级门”。
"""
from collections import Counter

gates = Counter()


def gate(kind, a, b):
    """一个两输入的门：输出比较晚到的那个输入再晚一级。"""
    gates[kind] += 1
    x, y = a[0], b[0]
    v = x & y if kind == "AND" else x | y if kind == "OR" else x ^ y
    return v, max(a[1], b[1]) + 1


def half_adder(a, b):
    return gate("XOR", a, b), gate("AND", a, b)


def full_adder(a, b, c):
    """把三个1位的数加起来，得到本位和进位，一共用5个门。"""
    s, c1 = half_adder(a, b)
    s, c2 = half_adder(s, c)
    return s, gate("OR", c1, c2)


def add(xs, ys):
    """逐位进位的加法器，低位在前。"""
    out, carry = [], None
    for x, y in zip(xs, ys):
        s, carry = (half_adder(x, y) if carry is None
                    else full_adder(x, y, carry))
        out.append(s)
    return out + [carry]


def multiply(a, b):
    """列竖式：b的每一位乘以整个a，得到一行，再逐行加起来。"""
    rows = [[gate("AND", x, y) for x in a] for y in b]
    acc, out = rows[0] + [(0, 0)], []
    for row in rows[1:]:
        out.append(acc[0])             # 最低位已经确定，不再参与加法
        acc = add(acc[1:], row)
    return out + acc


def bits(v, n):
    return [(v >> i & 1, 0) for i in range(n)]


def value(wires):
    return sum(w[0] << i for i, w in enumerate(wires))


def measure(f, *args):
    """返回(结果, 门数, 最长延迟)。"""
    gates.clear()
    out = f(*args)
    return value(out), sum(gates.values()), max(w[1] for w in out)


if __name__ == "__main__":
    ok = all(value(multiply(bits(a, 8), bits(b, 8))) == a * b
             for a in range(256) for b in range(256))
    print(f"8位乘法器，65,536种输入全部正确: {ok}\n")

    print("位宽  乘法器门数  相对8位  乘法器延迟    同位宽加法器门数")
    base = None
    for n in (4, 8, 16, 24, 32):
        full = bits(2 ** n - 1, n)
        v, g, d = measure(multiply, full, full)
        assert v == (2 ** n - 1) ** 2
        base = base or measure(multiply, bits(255, 8), bits(255, 8))[1]
        _, ga, _ = measure(add, full, full)
        print(f"{n:>4}{g:>12,}{g / base:>9.2f}{d:>12}{ga:>20,}")
