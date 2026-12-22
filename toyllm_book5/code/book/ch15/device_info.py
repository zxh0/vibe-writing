"""看看手里是什么样的TPU。

    python book/ch15/device_info.py

JAX能告诉我们的很少：几块芯片、什么型号、多少显存。单元的个数、频率、
片上存储的大小都查不到，官方文档写了一部分，其余的要靠后面的脚本去量。
"""

import os

from tpu import jax, jnp


def main():
    print(f"JAX {jax.__version__}，平台 {jax.default_backend()}")
    for d in jax.devices():
        print(f"芯片{d.id}：{d.device_kind}")
        stats = d.memory_stats() or {}
        for k, v in stats.items():
            big = f"（{v / 2**30:.2f}GiB）" if (v or 0) >= 1 << 30 else ""
            print(f"  {k:<32}{v!s:>14}{big}")
    print(f"主机的CPU有{os.cpu_count()}个核")
    x = jnp.arange(6, dtype=jnp.bfloat16).reshape(2, 3)
    print(f"\n算一个bf16的矩阵乘法，结果在{x.device}上：")
    print(x @ x.T)


if __name__ == "__main__":
    main()
