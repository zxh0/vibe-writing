"""先编译，再执行：TPU上启动一次计算是怎么回事。

    python book/ch15/dispatch.py

一、JAX和PyTorch一样是异步的：调用马上返回，结果过一会儿才算完。
二、一个函数第一次调用时，取图、编译、执行各要多久，以后呢。
三、同样的100步小运算，一步一步地发，和合在一个jit里发一次。
四、形状一变，就要重新编译。
"""

import time

from tpu import jax, jnp, med, pad, rand, rpad, time_call, us, wait


def clock(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def part_async():
    a = wait(rand(0, (8192, 8192)))
    f = jax.jit(lambda a: a @ a)
    wait(f(a))
    t0 = time.perf_counter()
    y = f(a)
    t1 = time.perf_counter()
    wait(y)
    t2 = time.perf_counter()
    print("一、8192的bf16方阵相乘")
    print(f"  调用返回 {us(t1 - t0)}，算完 {us(t2 - t0)}")


def part_compile():
    def f(x, w):
        for _ in range(10):
            x = jnp.tanh(x @ w)
        return x
    x, w = wait((rand(0, (128, 1024)), rand(1, (1024, 1024)) / 32))
    t_lower, lowered = clock(lambda: jax.jit(f).lower(x, w))
    t_compile, compiled = clock(lowered.compile)
    t_first, _ = clock(lambda: wait(compiled(x, w)))
    t_later = med(time_call(compiled, x, w))
    print("\n二、10层的小网络，每层一次矩阵乘法加tanh")
    for name, t in (("取图", t_lower), ("编译", t_compile),
                    ("第一次执行", t_first), ("以后每次执行", t_later)):
        print(f"  {pad(name, 14)}{us(t):>10}")


def part_launch():
    steps = 100
    x, a, b = wait((rand(0, (1, 576)), rand(1, (1, 576)), rand(2, (1, 576))))

    def body(x, a, b):
        return x * a + b
    one = jax.jit(body)

    @jax.jit
    def whole(x, a, b):
        for _ in range(steps):
            x = body(x, a, b)
        return x

    def by(fn):
        def run(x, a, b):
            for _ in range(steps):
                x = fn(x, a, b)
            return x
        return run
    print(f"\n三、576个数，x = x * a + b，做{steps}步")
    rows = [("不用jit，一个运算发一次", by(body), steps * 2),
            ("每一步是一个jit", by(one), steps),
            ("整个循环是一个jit", whole, 1)]
    print("  " + pad("", 26) + rpad("启动次数", 10) + rpad("一共", 10)
          + rpad("平均每步", 10))
    for name, fn, k in rows:
        t = med(time_call(fn, x, a, b))
        print(f"  {pad(name, 26)}{k:>10}{us(t):>10}{us(t / steps):>10}")
    t = med(time_call(one, x, a, b, reps=100))
    print(f"  发一次就等它算完：{us(t)}")


def part_shapes():
    f = jax.jit(lambda k, q: jax.nn.softmax(q @ k.T) @ k)
    q = wait(rand(0, (1, 64)))
    print("\n四、注意力的键一次比一次多一个（单位都是从调用到算完）")
    print("  " + rpad("键的个数", 8) + rpad("第一次", 12) + rpad("第二次", 12))
    for n in (128, 129, 130, 131, 128):
        k = wait(rand(1, (n, 64)))
        a, _ = clock(lambda: wait(f(k, q)))
        b, _ = clock(lambda: wait(f(k, q)))
        print(f"  {n:>8}{us(a):>12}{us(b):>12}")


if __name__ == "__main__":
    print(f"平台 {jax.default_backend()}")
    part_async()
    part_compile()
    part_launch()
    part_shapes()
