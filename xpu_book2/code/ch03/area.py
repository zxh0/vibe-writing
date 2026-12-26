# /// script
# requires-python = ">=3.10"
# ///
"""用公开的面积和能耗数据，比较不同数据类型的乘加单元。

数据转引自Bill Dally的报告，都是45nm工艺：能耗（pJ）出自Horowitz，
面积（平方微米）是用Design Compiler综合出来的结果。
"""
#             面积   能量
MUL = {"int8": (282, 0.2), "int32": (3495, 3.1),
       "fp16": (1640, 1.1), "fp32": (7700, 3.7)}
ADD = {"int8": (36, 0.03), "int32": (137, 0.1),
       "fp16": (1360, 0.4), "fp32": (4184, 0.9)}

# 乘加单元：乘法用什么类型，累加用什么类型
MACS = [("int8", "int32"), ("int32", "int32"), ("fp16", "fp16"),
        ("fp16", "fp32"), ("fp32", "fp32")]


def mac(mul, acc):
    """乘法器和加法器相加，不含寄存器、连线和格式转换。"""
    return tuple(m + a for m, a in zip(MUL[mul], ADD[acc]))


if __name__ == "__main__":
    big, _ = mac("fp32", "fp32")
    print("乘法   累加      面积(um2)  加法器占比   能量(pJ)  "
          "一个fp32单元的面积能放几个")
    for m, a in MACS:
        area, energy = mac(m, a)
        print(f"{m:<7}{a:<7}{area:>10,}{ADD[a][0] / area:>12.0%}"
              f"{energy:>11.1f}{big / area:>18.1f}")

    print("\n20,000个乘加单元（45nm，只算乘法器和加法器）")
    for m, a in (MACS[0], MACS[-1]):
        area, energy = mac(m, a)
        watt = 20000 * 700e6 * energy * 1e-12
        print(f"{m:<5} 面积 {20000 * area / 1e6:>6.1f} mm2   "
              f"700MHz满负荷功耗 {watt:>5.1f} W")

    area = 65536 * mac("int8", "int32")[0] / 1e6
    print(f"\n65,536个int8单元: 45nm {area:.1f} mm2，"
          f"换算到28nm {area * (28 / 45) ** 2:.1f} mm2")
