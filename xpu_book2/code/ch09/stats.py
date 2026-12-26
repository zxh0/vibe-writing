# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""统计每个负载用多少条指令，以及重叠执行能省多少时间。"""
import sys
from pathlib import Path

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / f"ch0{n}") for n in (2, 6, 7, 8)]
from control import generate, timeline
from demo import CLOCK, DRAM, HALF, S
from depth import score
from memory import attention
from size import benches
from workloads import macs

INST_PJ = 70.0              # 第2章：处理器执行一条指令的能量


def costs(shapes):
    """注意力的权重已经在片上，读取时间算0。返回按块号查询的函数。"""
    table = []
    for s in shapes:
        n = -(-s[1] // S) * -(-s[2] // S)
        table += [0 if attention(s) else DRAM] * n
    return table.__getitem__


if __name__ == "__main__":
    rows = []
    for name, shapes in benches():
        program = generate(shapes, S, HALF, io=False)
        t = {mode: timeline(program, S, costs(shapes), HALF, mode=mode)[-1][1]
             for mode in ("逐条", "读权重时停住", "重叠")}
        rows.append((name, shapes, program, t))

    print("                 指令数  平均每条(拍)  每条乘加(万次)"
          "  指令流(MB/s)  控制(pJ)")
    for name, shapes, program, t in rows:
        n, total, work = len(program), t["重叠"], macs(shapes)
        print(f"{name:<15}{n:>8,}{total / n:>13,.0f}{work / n / 1e4:>14,.1f}"
              f"{12 * n / (total / CLOCK) / 1e6:>15,.1f}"
              f"{INST_PJ * n / work:>12.5f}")
    print(f"如果每拍都要一条12字节的指令: {12 * CLOCK / 1e9:.1f} GB/s")

    print("\n周期数         逐条执行  读权重时停住    重叠执行"
          "   快了几倍      第8章")
    for name, shapes, program, t in rows:
        a, b, c = t.values()
        print(f"{name:<15}{a:>9,}{b:>13,}{c:>13,}{a / c:>11.2f}"
              f"{score(shapes)[0][0]:>12,}")
