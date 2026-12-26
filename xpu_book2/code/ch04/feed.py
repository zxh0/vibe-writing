# /// script
# requires-python = ">=3.10"
# ///
"""三种供数方案，每拍要从片上存储里读多少字节，读取本身要花多少瓦。"""
CLOCK = 700e6
SRAM = 100.0 / 8        # 从1MB片上存储里读1个字节的能量（pJ），同第2章


def report(name, bytes_per_cycle):
    rate = bytes_per_cycle * CLOCK
    print(f"{name}{bytes_per_cycle:>12,}{rate / 1e12:>14.2f}"
          f"{rate * SRAM * 1e-12:>12.1f}")


if __name__ == "__main__":
    S = 144
    print(f"{S}×{S}的阵列，{S * S:,}个乘加单元，每个数1字节")
    print("方案         每拍读字节数   带宽(TB/s)   功耗(W)")
    report("各取各的    ", 2 * S * S)
    report("广播或脉动  ", 2 * S)
