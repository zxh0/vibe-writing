"""第十五章各脚本共用的几个小工具：等结果、计时、对齐打印。

和GPU那边的gpu.py是同一个作用，但TPU上没有CUDA事件，也没有CUDA Graph。
要量一个很短的运算，就把它在jit里面循环很多遍，整个循环只启动一次，再
除以遍数。
"""

import statistics
import time
import unicodedata

try:
    import jax
    import jax.numpy as jnp
    from jax import lax
except ImportError:
    raise SystemExit("没有JAX")

BW, PEAK = 819e9, 197e12        # v5e每块芯片的官方规格：HBM带宽，bf16峰值


def wait(out):
    """等out里的数组都算完。"""
    jax.tree_util.tree_map(lambda a: a.block_until_ready(), out)
    return out


def time_call(fn, *args, reps=10, warmup=2):
    """fn(*args)从调用到算完的秒数，量reps次。"""
    for _ in range(warmup):
        wait(fn(*args))
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        wait(fn(*args))
        ts.append(time.perf_counter() - t0)
    return ts


def loop_time(op, x, *rest, n=50, reps=5):
    """y = op(i, x, *rest)平均每次要多久，i是第几遍。

    XLA很会偷懒：每一遍都一样的计算，它只算一次；没人用的结果，它不算。
    所以每一遍都把上一遍的y的第一个数写进x，让每一遍都依赖上一遍；最后
    一遍的y作为结果返回。权重要作为参数传进来，写成闭包就成了编译时的常数。
    """
    @jax.jit
    def run(x, rest):
        shape = jax.eval_shape(op, 0, x, *rest)

        def body(i, carry):
            x, y = carry
            v = (y[(0,) * y.ndim] * 1e-30).astype(x.dtype)
            x = lax.dynamic_update_slice(x, v.reshape((1,) * x.ndim),
                                         (0,) * x.ndim)
            return x, op(i, x, *rest)
        return lax.fori_loop(0, n, body,
                             (x, jnp.zeros(shape.shape, shape.dtype)))[1]
    return med(time_call(run, x, rest, reps=reps)) / n


def rand(seed, shape, dtype="bfloat16"):
    return jax.random.normal(jax.random.PRNGKey(seed), shape,
                             dtype=jnp.float32).astype(dtype)


def med(ts):
    return statistics.median(ts)


def us(t):
    """秒 -> 好读的字符串。"""
    if t < 1e-5:
        return f"{t * 1e6:.2f}us"
    if t < 1e-3:
        return f"{t * 1e6:.1f}us"
    if t < 1:
        return f"{t * 1e3:.2f}ms"
    return f"{t:.2f}s"


def size(n):
    """字节数 -> 好读的字符串。"""
    for unit, k in (("GiB", 30), ("MiB", 20), ("KiB", 10)):
        if n >= 1 << k:
            return f"{n / (1 << k):g}{unit}"
    return f"{n}B"


def width(text):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1
               for c in text)


def pad(text, w):
    """按显示宽度补空格：中文字符占两列。"""
    return text + " " * max(w - width(text), 0)


def rpad(text, w):
    """按显示宽度在左边补空格，用于右对齐的表头。"""
    return " " * max(w - width(text), 0) + text
