# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""用带DRAM和FIFO的估算层，看阵列什么时候会空等。"""
import sys
from math import ceil
from pathlib import Path

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / "ch05"), str(CODE / "ch06")]
from dataflow import energy
from memory import CLOCK, Tile, attention, score, timeline
from size import benches
from workloads import macs, workloads

S, DDR3 = 256, 34e9
DRAM_PJ = 250.0             # 从DRAM读1个字节的能量（pJ），同第2章


def dram_bytes(shapes):
    """要从DRAM读的权重，按整块计算。"""
    return sum(ceil(k / S) * ceil(n / S) * S * S
               for m, k, n in shapes if not attention((m, k, n)))


if __name__ == "__main__":
    need = S * CLOCK / 1e9
    D = ceil(S * S / (DDR3 / CLOCK))
    print(f"每拍{S}字节的输入: {need:.1f} GB/s，DRAM只有{DDR3 / 1e9:.0f} GB/s")
    print(f"从DRAM读一块权重（{S * S // 1024} KiB）: {D:,}拍")

    print("\n连续算100块权重，达到峰值的百分比")
    print("每块流过的行数   一步一步来   双缓冲   双缓冲+FIFO")
    for M in (64, 256, 1024, 1350, 2048, 4096):
        n = 100
        ideal = n * M
        serial = n * (D + S + M + 2 * (S - 1))
        # 只有双缓冲：备用寄存器空出来以后，才去DRAM读下一块
        double = D + S + (n - 1) * max(M, D + S) + M + 2 * (S - 1)
        full = timeline([Tile(M, D)] * n, S).cycles
        print(f"{M:>12,}{ideal / serial:>14.1%}{ideal / double:>11.1%}"
              f"{ideal / full:>12.1%}")

    print("\nLSTM，达到峰值的百分比")
    print("batch" + "".join(f"{f'{b} GB/s':>11}" for b in (34, 180, 700)))
    for batch in (1, 16, 64, 256, 1024, 2048):
        shapes = workloads(batch)["LSTM"]
        print(f"{batch:>5}" + "".join(
            f"{score(shapes, S, b * 1e9)[1]:>11.1%}" for b in (34, 180, 700)))

    print("\nFIFO深度对周期数的影响")
    print(f"{'':<16}" + "".join(f"{f'深度{d}':>10}" for d in (1, 2, 4, 8)))
    for name, shapes in benches():
        if name in ("MLP/64", "CNN/64", "Transformer/1", "Transformer/64"):
            print(f"{name:<16}" + "".join(
                f"{score(shapes, S, DDR3, d)[0].cycles:>12,}"
                for d in (1, 2, 4, 8)))

    print("\n一次矩阵乘法的输入加输出，最多占多少MiB")
    for name, shapes in benches():
        # 卷积的K包含im2col展开的9倍重复，存的时候只存一份
        top = max(m * ((k // 9 if name.startswith("CNN") else k) + n)
                  for m, k, n in shapes) / 2 ** 20
        print(f"{name:<16}{top:>8.2f}")

    print(f"让LSTM一次流过{D:,}行，需要{D * (2048 + 4096) / 2 ** 20:.1f} MiB")

    print("\n成绩单：第7章，256×256，DRAM 34 GB/s，FIFO深度4")
    print(f"{'':<15}     周期数  阵列利用率  等权重  达到峰值"
          "  每次乘加pJ  其中DRAM")
    for name, shapes in benches():
        r, p = score(shapes, S, DDR3)
        n = macs(shapes)
        d = dram_bytes(shapes) * DRAM_PJ / n
        e = sum(energy(*s, S, "权重") for s in shapes) / n + d
        print(f"{name:<15}{r.cycles:>11,}{n / (S * S * r.active):>12.1%}"
              f"{r.wait / r.cycles:>8.1%}{p:>10.1%}{e:>12.2f}{d:>10.2f}")
