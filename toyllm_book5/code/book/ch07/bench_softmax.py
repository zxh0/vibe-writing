"""量softmax：读三遍和读两遍，decode时行很长，以及一个block放多少个线程。

    python book/ch07/bench_softmax.py

时间都用CUDA Graph量，是GPU上的时间。PyTorch一栏是model.py里原来的写法，
包括乘scale、（prefill时）建掩码和填-inf、升到fp32、softmax、降回来。
“读写”按最少的情况算：读一遍分数，写一遍概率。

一、decode：9行（9个头、1个查询），每行L个分数，L从129到32768。
二、prefill：9个头、T个查询、T个键，带因果掩码，T从128到2048。
三、在线softmax，每个block的线程数，decode L=2048和prefill T=2048。
"""

import torch

import kernels
import model as M
from gpu import graph_time, pad, rpad, us

SCALE = 0.125


def cell(fn, nbytes):
    t = graph_time(fn, "cuda", n=20)
    return f"{us(t):>9}{nbytes / t / 1e9:>5.0f}"


def table(title, shapes, dtype):
    print(f"\n{title}，{str(dtype)[6:]}（每格：耗时和GB/s）")
    names = ["PyTorch", "三遍", "在线"]
    print(pad("形状", 16) + "".join(rpad(n, 16) for n in names))
    for H, T, L in shapes:
        x = torch.randn(H, T, L, device="cuda", dtype=dtype) * 3
        n = 2 * x.numel() * x.element_size()
        cells = [cell(lambda: M.softmax(x, SCALE), n)]
        for k in ("three", "online"):
            cells.append(cell(lambda: kernels.softmax(x, SCALE, kind=k), n))
        print(pad(f"({H}, {T}, {L})", 16) + "".join("  " + c for c in cells))


def threads():
    print("\n三、在线softmax，每个block的线程数（fp16）")
    print(pad("线程数", 8) + rpad("decode L=2048", 16)
          + rpad("prefill T=2048", 16))
    xs = [torch.randn(9, 1, 2048, device="cuda", dtype=torch.float16),
          torch.randn(9, 2048, 2048, device="cuda", dtype=torch.float16)]
    for t in (32, 64, 128, 256, 512, 1024):
        row = [cell(lambda: kernels.softmax(x, SCALE, threads=t),
                    2 * x.numel() * 2) for x in xs]
        print(f"{t:<8}" + "".join("  " + c for c in row))


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    M.USE_KERNELS = False
    for dtype in (torch.float32, torch.float16):
        table("一、decode", [(9, 1, L) for L in (129, 512, 2048, 8192, 32768)],
              dtype)
        table("二、prefill", [(9, T, T) for T in (128, 512, 2048)], dtype)
    threads()


if __name__ == "__main__":
    main()
