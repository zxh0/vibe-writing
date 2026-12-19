"""GPU是异步的：Python这一行跑完了，GPU可能还没算完。

    python book/ch02/async_demo.py

做三个小实验。一、发一个大矩阵乘法，不同步就看时间，再同步了看时间。
二、连发20个，看CPU发完用了多久、再等GPU算完又用了多久。三、几种会
悄悄同步的写法：.item()、打印、转成Python的数。
"""

import time

import torch

from gpu import default_device, pad, sync, us

N = 4096


def main():
    dev = default_device()
    a = torch.randn(N, N, device=dev)
    b = torch.randn(N, N, device=dev)
    for _ in range(3):                                   # 预热
        a @ b
    sync(dev)
    print(f"{dev}上，{N}x{N}的fp32矩阵乘法")

    t0 = time.perf_counter()
    c = a @ b
    t1 = time.perf_counter()
    sync(dev)
    t2 = time.perf_counter()
    print("\n一、发一个")
    print(f"  a @ b 这一行返回用了   {us(t1 - t0)}")
    print(f"  再等GPU算完又用了      {us(t2 - t1)}")

    t0 = time.perf_counter()
    for _ in range(20):
        c = a @ b
    t1 = time.perf_counter()
    sync(dev)
    t2 = time.perf_counter()
    print("\n二、连发20个")
    print(f"  CPU发完20个用了        {us(t1 - t0)}")
    print(f"  再等GPU算完又用了      {us(t2 - t1)}")

    print("\n三、会悄悄同步的写法：先发一个矩阵乘法，紧接着做下面这件事")
    for name, fn in (("c.sum().item()", lambda c: c.sum().item()),
                     ("float(c[0, 0])", lambda c: float(c[0, 0])),
                     ("c.cpu()", lambda c: c.cpu()),
                     ("c.sum()（不取值）", lambda c: c.sum())):
        sync(dev)
        t0 = time.perf_counter()
        c = a @ b
        fn(c)
        t1 = time.perf_counter()
        sync(dev)
        print(f"  {pad(name, 20)}这两行用了 {us(t1 - t0)}")


if __name__ == "__main__":
    main()
