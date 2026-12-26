# /// script
# requires-python = ">=3.10"
# ///
"""用公开的能耗数据，估算一次乘加在三种机器上各花多少能量。

能耗数据来自Horowitz在ISSCC 2014的报告（45nm、0.9V），单位都是皮焦（pJ）。
"""
MUL8, ADD32 = 0.2, 0.1        # 8位整数乘法，32位整数加法
INSTR = 70.0                  # 处理器执行一条指令的总开销
L1, SRAM = 20.0 / 8, 100.0 / 8  # 32KB缓存、1MB片上存储，每字节
DRAM = 2000.0 / 8             # 报告给的范围是1.3到2.6nJ每8字节，取2nJ

N = 256                       # 算N×N乘N×N的int8矩阵乘法
SIMD = 32                     # 一条256位的SIMD指令处理32个int8


def scalar():
    """每次乘加用两条指令：一条读内存，一条做乘加。每次读缓存只用到1个字节。"""
    return {"计算": MUL8 + ADD32, "指令": 2 * INSTR, "片上存储": 8 * L1}


def simd():
    """还是两条指令，但一条指令处理32个数，读出来的字节也全部用上。"""
    return {"计算": MUL8 + ADD32, "指令": 2 * INSTR / SIMD, "片上存储": L1}


def dedicated():
    """没有指令。输入和权重每字节用N次，每个32位结果只写一次。"""
    return {"计算": MUL8 + ADD32, "指令": 0.0,
            "片上存储": (1 + 1 + 4) * SRAM / N}


MACHINES = [("CPU，逐个计算", scalar), ("CPU，SIMD", simd),
            ("假想的专用芯片", dedicated)]


def pad(s, width):
    """按显示宽度补空格，一个汉字算两格。"""
    return s + " " * (width - sum(2 if ord(c) > 255 else 1 for c in s))


if __name__ == "__main__":
    print("一次乘加的能量（pJ），不含DRAM")
    print(pad("", 18) + "   计算     指令  片上存储      合计  计算占比")
    for name, f in MACHINES:
        e = f()
        total = sum(e.values())
        print(f"{pad(name, 18)}{e['计算']:>7.2f}{e['指令']:>9.2f}"
              f"{e['片上存储']:>10.2f}{total:>10.2f}{e['计算'] / total:>10.1%}")

    mac = MUL8 + ADD32
    print(f"\n从DRAM读1个字节: {DRAM:.0f} pJ，相当于{DRAM / MUL8:,.0f}次8位乘法")
    print("每个字节用多少次   每次乘加摊到的DRAM能量（pJ）   是乘加本身的几倍")
    for r in (1, 10, 100, 1000, 10000):
        print(f"{r:>16,}{DRAM / r:>26.3f}{DRAM / r / mac:>22.2f}")
