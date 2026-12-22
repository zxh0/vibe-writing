"""存储的层次：片上的VMEM、芯片旁边的HBM、主机的内存。

    python book/ch15/memory.py --json memory.json

一、y = x + 1和对x求和，数组从16KiB到1GiB。整个循环在一个jit里，数组小的时候
可以一直留在VMEM里，大到放不下，每一遍都要从HBM读。带宽掉下来的地方，就是
VMEM大致能给一个数组用的大小。
二、主机和TPU之间搬数据。
"""

import argparse
import json

import numpy as np

from tpu import BW, jax, jnp, loop_time, med, rpad, size, time_call, us, wait


def add_one(i, x):
    return x + 1


def total(i, x):
    return jnp.sum(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--max", type=int, default=30, help="最大的数组，2的几次方")
    args = ap.parse_args()
    print(f"平台 {jax.default_backend()}，HBM官方带宽{BW / 1e9:.0f}GB/s")
    print("\n一、fp32的数组，在jit里反复读写")
    print(rpad("大小", 8) + rpad("x + 1", 12) + rpad("GB/s", 8)
          + rpad("求和", 12) + rpad("GB/s", 8))
    rows = []
    for k in range(14, args.max + 1):
        nbytes = 1 << k
        # 摆成(行, 1024)，和常见的张量一样，不用一条很长的一维数组
        x = wait(jnp.ones((nbytes // 4096, 1024), jnp.float32))
        n = max(4, min(2000, (1 << 31) // nbytes))
        a, b = loop_time(add_one, x, n=n), loop_time(total, x, n=n)
        rows.append({"bytes": nbytes, "add": a, "sum": b})
        print(f"{size(nbytes):>8}{us(a):>12}{2 * nbytes / a / 1e9:>8.0f}"
              f"{us(b):>12}{nbytes / b / 1e9:>8.0f}")

    print("\n二、主机和TPU之间")
    print(rpad("大小", 8) + rpad("搬上去", 12) + rpad("GB/s", 8)
          + rpad("搬回来", 12) + rpad("GB/s", 8))
    host = []
    for k in (2, 12, 20, 24, 28):
        nbytes = 1 << k
        h = np.ones(nbytes // 4, np.float32)
        up = med(time_call(jax.device_put, h, reps=5))
        # 搬回来的数组会被缓存在主机上，所以每次都用一个新的
        fresh = [wait(jax.device_put(h) + i) for i in range(6)]
        it = iter(fresh)
        down = med(time_call(lambda: jnp_to_host(next(it)), reps=5, warmup=1))
        host.append({"bytes": nbytes, "up": up, "down": down})
        print(f"{size(nbytes):>8}{us(up):>12}{nbytes / up / 1e9:>8.2f}"
              f"{us(down):>12}{nbytes / down / 1e9:>8.2f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"device": rows, "host": host}, f, indent=1)


def jnp_to_host(x):
    np.asarray(x)
    return ()                                          # 已经等完了


if __name__ == "__main__":
    main()
