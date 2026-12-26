# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""如果重来一次：提高时钟，或者换更快的内存，各能快多少？"""
from math import prod

from apps import APPS, CLOCK, S, simulate

GDDR5 = S * S * CLOCK / 250         # 论文说拐点从1350移到250，由此反推带宽
PLANS = {"时钟×1.5": dict(clock=1.5 * CLOCK),
         "GDDR5": dict(bandwidth=GDDR5),
         "两者都换": dict(clock=1.5 * CLOCK, bandwidth=GDDR5),
         "HBM": dict(bandwidth=700e9)}
SHARE = {"MLP": 61, "LSTM": 29, "CNN": 5}       # 论文表1：部署的比例

if __name__ == "__main__":
    print(f"反推的GDDR5带宽: {GDDR5 / 1e9:.0f} GB/s")
    print("是原来速度的几倍")
    print("            " + "".join(f"{n:>8}" for n in APPS)
          + "    几何平均   加权平均")
    for plan, change in PLANS.items():
        up = {n: simulate(s, **change).tops / simulate(s).tops
              for n, s in APPS.items()}
        gm = prod(up.values()) ** (1 / len(up))
        # 同一类有两个应用时，各占一半
        kinds = {k: [v for n, v in up.items() if n.startswith(k)]
                 for k in SHARE}
        wm = (sum(SHARE[k] * sum(v) / len(v) for k, v in kinds.items())
              / sum(SHARE.values()))
        wide = sum(ord(c) > 0x2000 for c in plan)
        print(plan + " " * (12 - len(plan) - wide)
              + "".join(f"{v:>8.2f}" for v in up.values())
              + f"{gm:>12.2f}{wm:>11.2f}")
