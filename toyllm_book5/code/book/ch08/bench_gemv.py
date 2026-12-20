"""量矩阵乘向量：三种分工和cuBLAS，离显存带宽有多远，以及L2的影响。

    python book/ch08/bench_gemv.py

时间都用CUDA Graph量，是GPU上的时间。“读写”按最少的情况算：读一遍W和x，
写一遍y，几乎全是W。

真实的decode里，每个权重读完就要等下一步才再用，中间读过两百多MB别的
权重，L2里早就没有它了。反复调用同一个权重，从第二次起它就在L2里，量到
的时间会比实际乐观（第3章说过这个陷阱）。所以这里默认准备好几份同样大小
的权重，总共超过16MB，录进CUDA Graph的每一次调用轮流用下一份，L2是“冷”
的。第三部分专门对比冷热。

一、五个形状：q (576, 576)、k (192, 576)、gate (1536, 576)、down (576, 1536)、
    lm_head (49152, 576)，fp32和fp16，三种kernel和cuBLAS；最后按每步decode
    里各个形状用的次数，合计出一步decode的线性层要多久。
二、向量化的版本，一个block放几个warp。
三、同一个权重反复调用（热）和轮流调用好几份（冷）。
"""

import itertools

import torch
import torch.nn.functional as F

import kernels
from gpu import graph_time, pad, rpad, us

SHAPES = [("q", 576, 576), ("k", 192, 576), ("gate", 1536, 576),
          ("down", 576, 1536), ("lm_head", 49152, 576)]
COLD = 16 << 20                                   # 轮流用的权重总共至少16MB
# 每步decode里每个形状用几次：q和o、k和v、gate和up每层各两次，共30层
PER_STEP = {"q": 60, "k": 60, "gate": 60, "down": 30, "lm_head": 1}


def weights(rows, cols, dtype, cold=True):
    one = rows * cols * torch.tensor([], dtype=dtype).element_size()
    n = max(2, -(-COLD // one)) if cold else 1
    return [torch.randn(rows, cols, device="cuda", dtype=dtype) * 0.05
            for _ in range(n)]


def cell(make_fn, ws, x):
    it = itertools.cycle(ws)
    fn = lambda: make_fn(next(it), x)             # 录进图里的每一次换一份
    t = graph_time(fn, "cuda", n=max(20, len(ws)))
    w = ws[0]
    nbytes = (w.numel() + w.shape[1] + w.shape[0]) * w.element_size()
    return f"{us(t):>9}{nbytes / t / 1e9:>5.0f}", t


def kinds():
    names = ["cuBLAS", "一个线程", "一个warp", "向量化"]
    fns = [lambda w, x: F.linear(x, w),
           lambda w, x: kernels.gemv(x, w, kind="thread"),
           lambda w, x: kernels.gemv(x, w, kind="warp"),
           lambda w, x: kernels.gemv(x, w, kind="vec")]
    for dtype in (torch.float32, torch.float16):
        print(f"\n一、{str(dtype)[6:]}，L2是冷的（每格：耗时和GB/s）")
        print(pad("形状", 10) + "".join(rpad(n, 16) for n in names))
        total, nbytes = [0.0] * len(fns), 0
        for name, rows, cols in SHAPES:
            ws = weights(rows, cols, dtype)
            x = torch.randn(1, cols, device="cuda", dtype=dtype)
            cells = []
            for j, f in enumerate(fns):
                c, t = cell(f, ws, x)
                cells.append(c)
                total[j] += t * PER_STEP[name]
            nbytes += ws[0].numel() * ws[0].element_size() * PER_STEP[name]
            print(pad(name, 10) + "".join("  " + c for c in cells))
        print(pad("一步合计", 10) + "".join(f"  {us(t):>9}     "
                                         for t in total))
        print(f"一步decode的线性层要读{nbytes / 1e6:.1f}MB权重，"
              f"按每秒239GB算最快{us(nbytes / 239e9)}")


def warps():
    print("\n二、向量化，一个block放几个warp（fp16，冷）")
    print(pad("每block", 10) + rpad("gate", 16) + rpad("lm_head", 16))
    data = []
    for name, rows, cols in (SHAPES[2], SHAPES[4]):
        data.append((weights(rows, cols, torch.float16),
                     torch.randn(1, cols, device="cuda",
                                 dtype=torch.float16)))
    for w in (1, 2, 4, 8, 16, 32):
        row = [cell(lambda W, x: kernels.gemv(x, W, threads=32 * w), ws, x)[0]
               for ws, x in data]
        print(pad(f"{w}个warp", 10) + "".join("  " + c for c in row))


def hot_cold():
    print("\n三、同一个权重反复用（热）和轮流用好几份（冷），fp16")
    print(pad("形状", 10) + rpad("cuBLAS热", 16) + rpad("cuBLAS冷", 16)
          + rpad("向量化热", 16) + rpad("向量化冷", 16))
    for name, rows, cols in SHAPES:
        x = torch.randn(1, cols, device="cuda", dtype=torch.float16)
        hot = weights(rows, cols, torch.float16, cold=False)
        cold = weights(rows, cols, torch.float16)
        row = []
        for f in (lambda w, x: F.linear(x, w),
                  lambda w, x: kernels.gemv(x, w)):
            row += [cell(f, hot, x)[0], cell(f, cold, x)[0]]
        print(pad(name, 10) + "".join("  " + c for c in row))


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    kinds()
    warps()
    hot_cold()


if __name__ == "__main__":
    main()
