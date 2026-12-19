"""主机和设备之间搬数据：多快，最小要多久。

    python book/ch02/transfer.py

GPU有自己的显存，CPU上的张量要先拷过去才能算，算完的结果要拷回来才能看。
这个脚本量三件事：不同大小的数据在两个方向上的拷贝速度（普通内存和锁页内存
各一遍）；把SmolLM2的权重整个搬上GPU要多久；decode每一步都要做的两次小拷贝
（把新词元送上去，把挑中的词元编号取回来）各要多久。
"""

import time

import torch
from safetensors.torch import load_file

from gpu import med, sync, time_host, us
from model import MODEL_DIR

SIZES = [4, 4 << 10, 64 << 10, 1 << 20, 16 << 20, 256 << 20]


def human(n):
    for unit, k in (("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= k:
            return f"{n // k}{unit}"
    return f"{n}B"


def copies():
    print("拷贝一块数据，取中位数")
    print("（锁页内存：pin_memory，操作系统不会把它换到磁盘上）")
    print("  大小      方向        普通内存             锁页内存")
    for n in SIZES:
        host = torch.empty(n, dtype=torch.uint8)
        pinned = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        dev = torch.empty(n, dtype=torch.uint8, device="cuda")
        for name, make in (("主机→设备", lambda h: lambda: dev.copy_(h)),
                           ("设备→主机", lambda h: lambda: h.copy_(dev))):
            row = f"  {human(n):<10}{name:<8}"
            for h in (host, pinned):
                t = med(time_host(make(h), "cuda", reps=10 if n > 1e7 else 50))
                row += f"{us(t):>11}{n / t / 1e9:>8.2f}GB/s"
            print(row)


def weights():
    w = load_file(MODEL_DIR / "model.safetensors")
    nbytes = sum(v.numel() * v.element_size() for v in w.values())
    sync("cuda")
    s = time.perf_counter()
    g = {k: v.to("cuda") for k, v in w.items()}
    sync("cuda")
    t = time.perf_counter() - s
    print(f"\n把权重搬上GPU：{len(g)}个张量，{nbytes / 1e6:.1f}MB（bf16），"
          f"用了{us(t)}，{nbytes / t / 1e9:.2f}GB/s")


def per_step():
    logits = torch.randn(49152, device="cuda")
    up = med(time_host(lambda: torch.tensor([42], device="cuda"), "cuda",
                       reps=200))
    down = med(time_host(lambda: int(logits.argmax()), "cuda", reps=200))
    print("\ndecode每一步的两次小拷贝")
    print(f"  torch.tensor([42], device='cuda')   {us(up)}")
    print(f"  int(logits.argmax())                {us(down)}"
          "（含argmax的kernel）")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    copies()
    weights()
    per_step()


if __name__ == "__main__":
    main()
