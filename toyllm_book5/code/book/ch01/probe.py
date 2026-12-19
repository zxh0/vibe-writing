"""探路：后面几部分要用的工具，在这台机器上能不能用。

    python book/ch01/probe.py

不是正文的一部分，只回答几个动笔之前要先知道的问题：
GPU是什么型号、有多少个SM；nvcc能不能用，load_inline编译一个CUDA kernel
要多久；Triton能不能跑逐元素的kernel，tl.dot在这张卡上能不能用、多快。
每一项失败了都只打印错误，接着探下一项。
"""

import shutil
import subprocess
import sys
import time
import traceback

import torch


def section(title):
    print(f"\n== {title}")


def attempt(fn):
    try:
        fn()
    except Exception:                                     # 探路，什么错都要看
        print("失败：")
        print(traceback.format_exc(limit=3))


def env():
    p = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability()
    print(f"GPU      {p.name}，sm{cap[0]}{cap[1]}，"
          f"{p.multi_processor_count}个SM，显存{p.total_memory / 2**30:.1f}GiB")
    print(f"torch    {torch.__version__}，CUDA {torch.version.cuda}，"
          f"Python {sys.version.split()[0]}")
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    print(f"原生BF16 {'有' if bf16 else '没有'}")
    nvcc = shutil.which("nvcc")
    if nvcc:
        out = subprocess.run([nvcc, "--version"], capture_output=True,
                             text=True).stdout.strip().splitlines()[-1]
        print(f"nvcc     {nvcc}：{out}")
    else:
        print("nvcc     找不到")
    print(f"ninja    {shutil.which('ninja') or '找不到'}")


CUDA_SRC = r"""
__global__ void add_kernel(const float* x, const float* y, float* out,
                           int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + y[i];
}

torch::Tensor add(torch::Tensor x, torch::Tensor y) {
    auto out = torch::empty_like(x);
    int n = x.numel();
    add_kernel<<<(n + 255) / 256, 256>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}
"""


def cuda_kernel():
    from torch.utils.cpp_extension import load_inline
    t0 = time.perf_counter()
    mod = load_inline("probe_add",
                      cpp_sources="torch::Tensor add(torch::Tensor x, "
                                  "torch::Tensor y);",
                      cuda_sources=CUDA_SRC, functions=["add"])
    print(f"load_inline编译加载用了 {time.perf_counter() - t0:.1f}s")
    x = torch.randn(1_000_003, device="cuda")
    y = torch.randn_like(x)
    ok = torch.equal(mod.add(x, y), x + y)
    print(f"自己写的add和x + y逐位相同：{ok}")


def triton_kernels():
    import triton
    import triton.language as tl
    print(f"triton   {triton.__version__}")

    @triton.jit
    def add_kernel(x, y, out, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(out + offs,
                 tl.load(x + offs, mask=mask) + tl.load(y + offs, mask=mask),
                 mask=mask)

    x = torch.randn(1_000_003, device="cuda")
    y = torch.randn_like(x)
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(x.numel(), 1024),)](x, y, out, x.numel(),
                                                 BLOCK=1024)
    print(f"Triton的add和x + y逐位相同：{torch.equal(out, x + y)}")

    @triton.jit
    def matmul_kernel(a, b, c, K, sa, sb, sc,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        rm = tl.program_id(0) * BM + tl.arange(0, BM)
        rn = tl.program_id(1) * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            at = tl.load(a + rm[:, None] * sa + (k + rk)[None, :])
            bt = tl.load(b + (k + rk)[:, None] * sb + rn[None, :])
            acc += tl.dot(at, bt)
        tl.store(c + rm[:, None] * sc + rn[None, :], acc.to(tl.float16))

    n = 2048
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    c = torch.empty_like(a)

    def ours():
        matmul_kernel[(n // 64, n // 64)](a, b, c, n, n, n, n,
                                          BM=64, BN=64, BK=32)
    ours()
    ref = a.float() @ b.float()
    err = (c.float() - ref).abs().max() / ref.abs().max()
    print(f"tl.dot矩阵乘法 {n}x{n} fp16，相对误差 {err:.2e}")
    for name, fn in (("Triton", ours), ("torch", lambda: a @ b)):
        print(f"  {name:<7}{2 * n**3 / bench(fn) / 1e12:6.1f} TFLOPS")


def bench(fn, reps=20):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def main():
    if not torch.cuda.is_available():
        print("没有CUDA，什么也探不了")
        return
    section("环境")
    env()
    section("CUDA C++：load_inline")
    attempt(cuda_kernel)
    section("Triton")
    attempt(triton_kernels)


if __name__ == "__main__":
    main()
