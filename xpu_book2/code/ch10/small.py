# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""把芯片和负载都缩小32倍，用精确层执行真正的指令，核对结果和占比。"""
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).parents[1]
sys.path += [str(CODE / f"ch0{n}") for n in (8, 9)]
from apps import APPS, simulate
from chip import Layer, reference
from control import gather, generate, run, timeline

if __name__ == "__main__":
    rng = np.random.default_rng(10)
    S, HALF, DRAM = 8, 64, 42           # 256/32，2048/32，1350/32
    print(f"{S}×{S}的芯片，每个应用取一层")
    print("          指令数     周期数   和NumPy一致   和公式一致"
          "   阵列工作  256×256的估算")
    for name in ("MLP0", "LSTM0", "CNN0"):
        M, K, N = APPS[name][0]
        big = simulate([(M, K, N)]).active
        M, K, N = round(M / 32), K // 32, N // 32
        layers = [Layer(rng.integers(-127, 128, (K, N)),
                        rng.integers(-999, 999, N), 181, 18)]
        X = rng.integers(-128, 128, (M, K))
        program = generate([(M, K, N)], S, HALF)
        rows, t = run(program, X, layers, S, DRAM, HALF)
        ok = (gather(rows, M, N) == reference(X, layers)).all()
        same = t == timeline(program, S, DRAM, HALF, host=1)[-1][1]
        # 只看芯片内部时，去掉读写主机内存的时间
        inside = timeline(generate([(M, K, N)], S, HALF, io=False),
                          S, DRAM, HALF)[-1][1]
        busy = sum(p.rows for p in program if p.op == "MATMUL") / inside
        print(f"{name:<6}{len(program):>10}{t:>11,}{str(ok):>12}"
              f"{str(same):>13}{busy:>13.1%}{big:>14.1%}")
