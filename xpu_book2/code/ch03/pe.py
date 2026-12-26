# /// script
# requires-python = ">=3.10"
# ///
"""模拟器的第一块积木：一个PE，每拍做一次int8乘加。"""


def wrap(v, bits):
    """只留下低bits位，按补码解释，这是硬件加法器的自然行为。"""
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def saturate(v, bits):
    """超出范围就停在边界上，硬件需要多加一点判断逻辑。"""
    top = 1 << (bits - 1)
    return max(-top, min(top - 1, v))


class PE:
    """一个乘加单元：乘法器、加法器，和一个累加寄存器。"""

    def __init__(self, acc_bits=32, overflow=wrap):
        self.acc_bits, self.overflow = acc_bits, overflow
        self.acc = 0                    # 寄存器，只在时钟沿改变

    def tick(self, a, b, clear=False):
        """一个时钟周期。clear表示丢掉旧的和，从这一对数重新开始。"""
        assert -128 <= a <= 127 and -128 <= b <= 127
        product = a * b                 # 组合逻辑：乘法器，结果16位
        total = product + (0 if clear else self.acc)    # 组合逻辑：加法器
        self.acc = self.overflow(total, self.acc_bits)  # 时钟沿：写寄存器


def need_bits(k):
    """k个最大的乘积(-128)*(-128)相加，有符号整数需要多少位。"""
    return (k * 128 * 128).bit_length() + 1


if __name__ == "__main__":
    xs, ws = [3, -5, 127, 2], [10, 4, 127, -128]
    pe = PE()
    print("周期     a     b     a*b   寄存器")
    for t, (a, b) in enumerate(zip(xs, ws)):
        pe.tick(a, b, clear=(t == 0))
        print(f"{t:>4}{a:>6}{b:>6}{a * b:>8}{pe.acc:>9}")

    print("\n一直输入 127 * 127")
    print("周期     正确值   16位回绕   16位饱和       32位")
    pes = [PE(16), PE(16, saturate), PE(32)]
    for t in range(5):
        for p in pes:
            p.tick(127, 127)
        print(f"{t:>4}{(t + 1) * 127 * 127:>11,}"
              + "".join(f"{p.acc:>11,}" for p in pes))

    print("\n累加K个乘积，最坏情况需要的位数")
    for k in (1, 2, 256, 784, 4096, 65536, 131071, 131072):
        print(f"K = {k:>7,}  {need_bits(k)} 位")
