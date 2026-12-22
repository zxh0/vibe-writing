"""第十二章：用Triton重写第二部分的几个kernel。

silu、silu_mul、silu_mul_cat、rope、rms_norm、add_rms_norm、softmax，每个
分成两部分：带@triton.jit的是kernel，由Triton编译成GPU代码；后面同名的
普通函数负责分配输出、算出要启动多少个程序。

kernel里写的是“一个程序”处理一块数据：tl.program_id是第几个程序，
tl.arange(0, BLOCK)是块里各元素的编号，load、store和四则运算都是对整块做的。
标了tl.constexpr的参数在编译时就要知道，换一个值就重新编译一次；块的
大小必须是2的幂。中间一律用fp32算，和CUDA版一样。
"""

import torch
import triton
import triton.language as tl

HALF = 32                       # 每个头64维，RoPE两两配成32对
LOW = -1e30                     # softmax里代替负无穷，免得算出inf - inf


# ---- silu ---------------------------------------------------------------

@triton.jit
def silu_kernel(x, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n                                  # 多出来的元素不读也不写
    v = tl.load(x + i, mask=mask, other=0.0)
    tl.store(out + i, v / (1.0 + tl.exp(-v)), mask=mask)


def silu(x, block=1024, num_warps=4):
    x = x.contiguous()
    out, n = torch.empty_like(x), x.numel()
    silu_kernel[(triton.cdiv(n, block),)](x, out, n, BLOCK=block,
                                          num_warps=num_warps)
    return out


# ---- silu_mul -----------------------------------------------------------

@triton.jit
def silu_mul_kernel(gate, up, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    g = tl.load(gate + i, mask=mask, other=0.0)
    u = tl.load(up + i, mask=mask, other=0.0)
    g32 = g.to(tl.float32)
    y = g32 / (1.0 + tl.exp(-g32)) * u.to(tl.float32)
    tl.store(out + i, y.to(g.dtype), mask=mask)


def silu_mul(gate, up, block=1024, num_warps=4):
    gate, up = gate.contiguous(), up.contiguous()
    out, n = torch.empty_like(gate), gate.numel()
    silu_mul_kernel[(triton.cdiv(n, block),)](gate, up, out, n, BLOCK=block,
                                              num_warps=num_warps)
    return out


@triton.jit
def silu_mul_cat_kernel(gu, out, F, BLOCK: tl.constexpr):
    r = tl.program_id(0)                          # 第几行
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < F
    g = tl.load(gu + r * 2 * F + c, mask=mask, other=0.0)
    u = tl.load(gu + r * 2 * F + F + c, mask=mask, other=0.0)
    g32 = g.to(tl.float32)
    y = g32 / (1.0 + tl.exp(-g32)) * u.to(tl.float32)
    tl.store(out + r * F + c, y.to(g.dtype), mask=mask)


def silu_mul_cat(gu, block=512, num_warps=4):
    """gu是(T, 2F)，前F列是gate、后F列是up，返回(T, F)。"""
    gu = gu.contiguous()
    T, F = gu.shape[0], gu.shape[1] // 2
    out = torch.empty((T, F), dtype=gu.dtype, device=gu.device)
    silu_mul_cat_kernel[(T, triton.cdiv(F, block))](
        gu, out, F, BLOCK=block, num_warps=num_warps)
    return out


# ---- RoPE ---------------------------------------------------------------

@triton.jit
def rope_kernel(x, cos, sin, out, T, sh, st, BT: tl.constexpr,
                HALF: tl.constexpr):
    h = tl.program_id(0)                          # 一个程序算一个头的BT行
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    j = tl.arange(0, HALF)
    t, j = t[:, None], j[None, :]                 # 合起来是(BT, HALF)的一块
    mask = t < T
    xa = x + h * sh + t * st + j                  # 前32维的地址
    a = tl.load(xa, mask=mask, other=0.0)
    b = tl.load(xa + HALF, mask=mask, other=0.0)
    c = tl.load(cos + t * 2 * HALF + j, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(sin + t * 2 * HALF + j, mask=mask, other=0.0).to(tl.float32)
    a32, b32 = a.to(tl.float32), b.to(tl.float32)
    o = out + (h * T + t) * 2 * HALF + j
    tl.store(o, (a32 * c - b32 * s).to(a.dtype), mask=mask)
    tl.store(o + HALF, (b32 * c + a32 * s).to(a.dtype), mask=mask)


# 和上面算的一样，只是把块写成(HALF, BT)：先走遍各行，再走下一对。
# 第5章的CUDA版这样写，相邻线程读的数据就不相邻了；Triton呢？
@triton.jit
def rope_swapped_kernel(x, cos, sin, out, T, sh, st, BT: tl.constexpr,
                        HALF: tl.constexpr):
    h = tl.program_id(0)
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    j = tl.arange(0, HALF)
    t, j = t[None, :], j[:, None]                 # 只有这一行不同
    mask = t < T
    xa = x + h * sh + t * st + j
    a = tl.load(xa, mask=mask, other=0.0)
    b = tl.load(xa + HALF, mask=mask, other=0.0)
    c = tl.load(cos + t * 2 * HALF + j, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(sin + t * 2 * HALF + j, mask=mask, other=0.0).to(tl.float32)
    a32, b32 = a.to(tl.float32), b.to(tl.float32)
    o = out + (h * T + t) * 2 * HALF + j
    tl.store(o, (a32 * c - b32 * s).to(a.dtype), mask=mask)
    tl.store(o + HALF, (b32 * c + a32 * s).to(a.dtype), mask=mask)


def rope(x, cos, sin, swapped=False):
    """x是(H, T, 64)，可以是转置过来的视图；返回连续的(H, T, 64)。"""
    H, T, _ = x.shape
    out = torch.empty((H, T, 2 * HALF), dtype=x.dtype, device=x.device)
    bt, warps = (1, 1) if T == 1 else (16, 4)     # decode时一个程序只有一行
    kernel = rope_swapped_kernel if swapped else rope_kernel
    kernel[(H, triton.cdiv(T, bt))](
        x, cos, sin, out, T, x.stride(0), x.stride(1), BT=bt, HALF=HALF,
        num_warps=warps)
    return out


# ---- RMSNorm ------------------------------------------------------------

@triton.jit
def rms_norm_kernel(x, w, out, D, inv_D, eps, BLOCK: tl.constexpr):
    r = tl.program_id(0)                          # 一个程序算一行
    i = tl.arange(0, BLOCK)
    mask = i < D
    v = tl.load(x + r * D + i, mask=mask, other=0.0)
    v32 = v.to(tl.float32)
    scale = tl.rsqrt(tl.sum(v32 * v32, axis=0) * inv_D + eps)
    n = (v32 * scale).to(v.dtype).to(tl.float32)  # 和transformers一样舍入
    g = tl.load(w + i, mask=mask, other=0.0).to(tl.float32)
    tl.store(out + r * D + i, (n * g).to(v.dtype), mask=mask)


def rms_norm(x, w, eps, num_warps=4):
    x = x.contiguous()
    T, D = x.shape
    out = torch.empty_like(x)
    rms_norm_kernel[(T,)](x, w, out, D, 1.0 / D, eps,
                          BLOCK=triton.next_power_of_2(D),
                          num_warps=num_warps)
    return out


@triton.jit
def add_rms_norm_kernel(x, d, w, out, D, inv_D, eps, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    mask = i < D
    a = tl.load(x + r * D + i, mask=mask, other=0.0)
    b = tl.load(d + r * D + i, mask=mask, other=0.0)
    v = (a.to(tl.float32) + b.to(tl.float32)).to(a.dtype)      # 残差加法
    tl.store(x + r * D + i, v, mask=mask)
    v32 = v.to(tl.float32)
    scale = tl.rsqrt(tl.sum(v32 * v32, axis=0) * inv_D + eps)
    n = (v32 * scale).to(v.dtype).to(tl.float32)
    g = tl.load(w + i, mask=mask, other=0.0).to(tl.float32)
    tl.store(out + r * D + i, (n * g).to(v.dtype), mask=mask)


def add_rms_norm(x, d, w, eps, num_warps=4):
    """x += d（原地，x要连续），返回RMSNorm(x)。"""
    assert x.is_contiguous()
    T, D = x.shape
    out = torch.empty_like(x)
    add_rms_norm_kernel[(T,)](x, d.contiguous(), w, out, D, 1.0 / D, eps,
                              BLOCK=triton.next_power_of_2(D),
                              num_warps=num_warps)
    return out


# ---- softmax ------------------------------------------------------------

# 整行放进一块：读一遍，剩下的都在寄存器里做
@triton.jit
def softmax_kernel(x, out, T, L, scale, LOW: tl.constexpr,
                   BLOCK: tl.constexpr):
    r = tl.program_id(0)
    see = L - T + r % T + 1                       # 因果掩码：能看到几个键
    i = tl.arange(0, BLOCK)
    v = tl.load(x + r * L + i, mask=i < see, other=0.0)
    z = tl.where(i < see, v.to(tl.float32) * scale, LOW)
    e = tl.exp(z - tl.max(z, axis=0))
    e = tl.where(i < see, e, 0.0)
    p = e / tl.sum(e, axis=0)
    tl.store(out + r * L + i, p.to(v.dtype), mask=i < L)


# 在线softmax：一行分成很多块，用循环一块一块地走。块里的每个位置各记
# 自己见过的最大值m、以m为基准的和s，走完再合起来；第二个循环写结果
@triton.jit
def softmax_online_kernel(x, out, T, L, scale, LOW: tl.constexpr,
                          BLOCK: tl.constexpr):
    r = tl.program_id(0)
    see = L - T + r % T + 1
    m = tl.full((BLOCK,), LOW, tl.float32)
    s = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, see, BLOCK):
        i = start + tl.arange(0, BLOCK)
        v = tl.load(x + r * L + i, mask=i < see, other=0.0)
        z = tl.where(i < see, v.to(tl.float32) * scale, LOW)
        m_new = tl.maximum(m, z)
        e = tl.where(i < see, tl.exp(z - m_new), 0.0)
        s = s * tl.exp(m - m_new) + e
        m = m_new
    top = tl.max(m, axis=0)
    total = tl.sum(s * tl.exp(m - top), axis=0)
    for start in range(0, L, BLOCK):
        i = start + tl.arange(0, BLOCK)
        v = tl.load(x + r * L + i, mask=i < see, other=0.0)
        e = tl.exp(v.to(tl.float32) * scale - top) / total
        p = tl.where(i < see, e, 0.0)
        tl.store(out + r * L + i, p.to(v.dtype), mask=i < L)


def softmax(x, scale, kind="online", block=256, num_warps=4):
    """x是注意力分数(H, T, L)，返回同样形状的概率，掩码规则和CUDA版一样。
    kind：one整行一块，块的大小随L变，每换一档要重新编译；online分块。"""
    x = x.contiguous()
    H, T, L = x.shape
    out = torch.empty_like(x)
    if kind == "one":
        kernel, block = softmax_kernel, triton.next_power_of_2(L)
    else:
        kernel = softmax_online_kernel
    kernel[(H * T,)](x, out, T, L, scale, LOW=LOW, BLOCK=block,
                     num_warps=num_warps)
    return out
