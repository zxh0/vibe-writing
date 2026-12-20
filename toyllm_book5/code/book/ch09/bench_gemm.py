"""量矩阵乘矩阵：五种写法和cuBLAS，各能达到多少TFLOPS，离峰值多远。

    python book/ch09/bench_gemm.py

时间用CUDA事件量，每种先跑一遍热身，再量5次取中位数。矩阵乘法要几百
微秒到几百毫秒，CPU发kernel的那几微秒可以忽略。M x K乘K x N要做2MNK次
运算。T4的峰值（规格）：fp32 8.1TFLOPS，fp16用Tensor Core 65TFLOPS。

一、方阵：M = N = K = 1024、2048、4096，fp32和fp16。朴素的写法在4096上
    太慢，只量到2048。
二、prefill时真实的形状：T个词元，30层、每层7个线性层，再加lm_head，
    合计一次prefill的线性层要多久；T = 128、512、2048，fp16。
"""

import torch
import torch.nn.functional as F

import kernels
from gpu import med, pad, rpad, time_events, us

KINDS = ["naive", "tiled", "reg", "wmma", "wmma_tiled"]
NAMES = {"naive": "朴素", "tiled": "分块", "reg": "两级分块",
         "wmma": "TC", "wmma_tiled": "TC分块"}
# 一层里的7个线性层(N, K)，以及lm_head
LAYER = [(576, 576), (192, 576), (192, 576), (576, 576),
         (1536, 576), (1536, 576), (576, 1536)]
HEAD = (49152, 576)


def timed(fn):
    return med(time_events(fn, "cuda", reps=5, warmup=1))


def squares():
    print("一、方阵（每格：TFLOPS）")
    for dtype in (torch.float32, torch.float16):
        kinds = KINDS if dtype == torch.float16 else KINDS[:3]
        print(f"\n{str(dtype)[6:]}")
        print(pad("大小", 8) + rpad("cuBLAS", 9)
              + "".join(rpad(NAMES[k], 9) for k in kinds))
        for n in (1024, 2048, 4096):
            a = torch.randn(n, n, device="cuda", dtype=dtype)
            w = torch.randn(n, n, device="cuda", dtype=dtype)
            flops = 2 * n ** 3
            row = [flops / timed(lambda: F.linear(a, w)) / 1e12]
            for k in kinds:
                if k == "naive" and n > 2048:
                    row.append(None)
                    continue
                row.append(flops / timed(
                    lambda: kernels.gemm(a, w, kind=k)) / 1e12)
            print(pad(str(n), 8) + "".join(
                f"{v:>9.2f}" if v is not None else f"{'-':>9}" for v in row))


def prefill():
    print("\n二、一次prefill的全部线性层，fp16（30层，每层7个，加lm_head）")
    print(pad("词元数", 8) + rpad("cuBLAS", 11)
          + "".join(rpad(NAMES[k], 11) for k in KINDS[1:]))
    ws = {s: torch.randn(*s, device="cuda", dtype=torch.float16) * 0.05
          for s in LAYER + [HEAD]}
    for T in (128, 512, 2048):
        xs = {K: torch.randn(T, K, device="cuda", dtype=torch.float16)
              for K in (576, 1536)}
        flops = 2 * T * (30 * sum(n * k for n, k in LAYER)
                         + HEAD[0] * HEAD[1])
        row = []
        for f in [lambda x, w: F.linear(x, w)] + [
                (lambda k: lambda x, w: kernels.gemm(x, w, kind=k))(k)
                for k in KINDS[1:]]:
            t = 0.0
            for s in LAYER:
                t += 30 * timed(lambda: f(xs[s[1]], ws[s]))
            t += timed(lambda: f(xs[576], ws[HEAD]))
            row.append(t)
        print(pad(str(T), 8) + "".join(f"{us(t):>11}" for t in row))
        print(pad("", 8) + "".join(f"{flops / t / 1e12:>9.1f}TF"
                                   for t in row))


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    squares()
    prefill()


if __name__ == "__main__":
    main()
