"""第一个CUDA kernel：编译、调用、核对，再看清楚哪个线程算哪个元素。

    python book/ch04/first_kernel.py

一、用load_inline编译silu_mul.cu，记下用了多久。
二、自己写的silu和F.silu核对：100万个随机数，再加上几个特殊的值。
三、whoami：10个元素，每个block 4个线程，打印每个线程的编号。
"""

import torch
import torch.nn.functional as F

import kernels


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    print(f"一、load_inline编译并加载，用了 {kernels.compile_seconds:.1f}s")

    x = torch.randn(1_000_003, device="cuda") * 10
    special = torch.tensor([0.0, -0.0, 1e-30, 88.0, -88.0, 100.0, -100.0,
                            float("inf"), float("-inf")], device="cuda")
    x = torch.cat([x, special])
    ours, ref = kernels.silu(x), F.silu(x)
    same = (ours == ref) | (ours.isnan() & ref.isnan())
    print(f"\n二、{x.numel():,}个数，"
          f"和F.silu逐位相同的有 {int(same.sum()):,}个")
    diff = (ours - ref).abs()[torch.isfinite(ref)]
    print(f"   最大绝对误差 {diff.max().item():.3e}")
    for v, a, b in zip(special.tolist(), kernels.silu(special).tolist(),
                       F.silu(special).tolist()):
        print(f"   silu({v:>8g}) = {a:<12g} F.silu: {b:g}")

    n, threads = 10, 4
    block, thread, index, active = (t.tolist()
                                    for t in kernels.whoami(n, threads))
    print(f"\n三、n={n}，每个block {threads}个线程，"
          f"一共 {len(index)} 个线程")
    print("   blockIdx.x  threadIdx.x       i")
    for b, t, i, a in zip(block, thread, index, active):
        note = f"算第{i}个" if a else "i >= n，什么也不做"
        print(f"   {b:>10}{t:>13}{i:>8}    {note}")


if __name__ == "__main__":
    main()
