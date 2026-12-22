"""第十三章：用Triton写矩阵乘向量、矩阵乘矩阵和注意力。

gemv        decode时的线性层，一个程序算输出的BR行，逐列扫过整个矩阵。
gemm        prefill时的线性层，用tl.dot做块和块的乘法；块的大小可以
            指定，也可以让triton.autotune挑（tuned=True）。
attention   decode：一个程序算一个头、一段64个键，另一个kernel把各段
            合起来（FlashDecoding）；prefill：分块的在线softmax
            （FlashAttention），块和块之间用tl.dot。

逐元素和归约的几个kernel在triton_kernels.py里，和第12章一样。
"""

import torch
import triton
import triton.language as tl

DIM = 64                        # 每个头64维
LOW = -1e30                     # softmax里代替负无穷，免得算出inf - inf


# ---- 矩阵乘向量 ----------------------------------------------------------

@triton.jit
def gemv_kernel(x, w, out, K, BR: tl.constexpr, BC: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)       # 输出的BR行
    acc = tl.zeros((BR, BC), dtype=tl.float32)
    for k in range(0, K, BC):                          # 一次BC列
        c = k + tl.arange(0, BC)
        wt = tl.load(w + r[:, None] * K + c[None, :]).to(tl.float32)
        xt = tl.load(x + c).to(tl.float32)
        acc += wt * xt[None, :]                        # 先各加各的
    y = tl.sum(acc, axis=1)                            # 最后每行加成一个数
    tl.store(out + r, y.to(x.dtype.element_ty))


def gemv(x, w, br=8, bc=64, num_warps=4):
    """x是(1, K)，w是(N, K)，返回(1, N)，和F.linear(x, w)一样。
    N要是br的倍数，K要是bc的倍数，模型里的形状都满足。"""
    N, K = w.shape
    assert N % br == 0 and K % bc == 0
    out = torch.empty((1, N), dtype=x.dtype, device=x.device)
    gemv_kernel[(N // br,)](x.contiguous(), w, out, K, BR=br, BC=bc,
                            num_warps=num_warps)
    return out


# ---- 矩阵乘矩阵 ----------------------------------------------------------

@triton.jit
def gemm_kernel(a, w, out, M, N, K, BM: tl.constexpr, BN: tl.constexpr,
                BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = m[:, None] < M                              # 最后一块可能不满
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        at = tl.load(a + m[:, None] * K + k[None, :], mask=mask, other=0.0)
        wt = tl.load(w + n[:, None] * K + k[None, :])
        acc += tl.dot(at, tl.trans(wt))                # (BM, BK)乘(BK, BN)
    o = out + m[:, None] * N + n[None, :]
    tl.store(o, acc.to(a.dtype.element_ty), mask=mask)


# 让Triton自己挑：第一次遇到新的(M, N, K)时，每种配置都编译、试跑一遍，
# 记下最快的一种，以后一直用它
CONFIGS = [triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=nw)
           for bm, bn in ((32, 32), (32, 64), (64, 64))
           for bk in (32, 64) for nw in (4, 8)]
gemm_tuned_kernel = triton.autotune(configs=CONFIGS,
                                    key=["M", "N", "K"])(gemm_kernel)


def gemm(a, w, bm=32, bn=32, bk=32, num_warps=4, tuned=False):
    """a是(M, K)，w是(N, K)，返回(M, N)，和F.linear(a, w)一样。"""
    a = a.contiguous()
    (M, K), N = a.shape, w.shape[0]
    out = torch.empty((M, N), dtype=a.dtype, device=a.device)
    if tuned:
        grid = lambda META: (triton.cdiv(M, META["BM"]),
                             triton.cdiv(N, META["BN"]))
        gemm_tuned_kernel[grid](a, w, out, M, N, K)
        return out
    assert N % bn == 0 and K % bk == 0
    gemm_kernel[(triton.cdiv(M, bm), N // bn)](
        a, w, out, M, N, K, BM=bm, BN=bn, BK=bk, num_warps=num_warps)
    return out


# ---- 注意力，decode ------------------------------------------------------

@triton.jit
def attn_part_kernel(q, k, v, part, Lp, L, S, ks, vs, group, scale,
                     LEN_IN_MEM: tl.constexpr, LOW: tl.constexpr,
                     BL: tl.constexpr, DIM: tl.constexpr):
    h, seg = tl.program_id(0), tl.program_id(1)        # 第几个头，第几段
    if LEN_IN_MEM:
        n = tl.load(Lp)                                # 长度从显存里读
    else:
        n = L
    d = tl.arange(0, DIM)
    j = seg * BL + tl.arange(0, BL)                    # 这一段的键
    see = j < n
    addr = j[:, None] * DIM + d[None, :]
    g = h // group                                     # 共用第几组键值
    qt = tl.load(q + h * DIM + d).to(tl.float32) * scale
    kt = tl.load(k + g * ks + addr, mask=see[:, None], other=0.0)
    z = tl.sum(kt.to(tl.float32) * qt[None, :], axis=1)         # (BL,)
    z = tl.where(see, z, LOW)
    m = tl.max(z, axis=0)
    p = tl.where(see, tl.exp(z - m), 0.0)
    vt = tl.load(v + g * vs + addr, mask=see[:, None], other=0.0)
    o = tl.sum(vt.to(tl.float32) * p[:, None], axis=0)          # (DIM,)
    dst = part + (h * S + seg) * (DIM + 2)
    tl.store(dst, m)
    tl.store(dst + 1, tl.sum(p, axis=0))
    tl.store(dst + 2 + d, o)


@triton.jit
def attn_merge_kernel(part, out, S, LOW: tl.constexpr, BS: tl.constexpr,
                      DIM: tl.constexpr):
    h = tl.program_id(0)
    d = tl.arange(0, DIM)
    i = tl.arange(0, BS)                               # 各段一次读进来
    ok = i < S
    src = part + (h * S + i) * (DIM + 2)
    m = tl.load(src, mask=ok, other=LOW)
    s = tl.load(src + 1, mask=ok, other=0.0)
    o = tl.load(src[:, None] + 2 + d[None, :], mask=ok[:, None], other=0.0)
    f = tl.exp(m - tl.max(m, axis=0))                  # 统一到同一个最大值
    y = tl.sum(o * f[:, None], axis=0) / tl.sum(s * f, axis=0)
    tl.store(out + h * DIM + d, y.to(out.dtype.element_ty))


# ---- 注意力，prefill -----------------------------------------------------

@triton.jit
def attn_prefill_kernel(q, k, v, out, T, L, ks, vs, group, scale,
                        LOW: tl.constexpr, BQ: tl.constexpr,
                        BL: tl.constexpr, DIM: tl.constexpr):
    h = tl.program_id(0)
    t = tl.program_id(1) * BQ + tl.arange(0, BQ)       # 这一块查询
    d = tl.arange(0, DIM)
    row = t[:, None] < T
    qa = (h * T + t[:, None]) * DIM + d[None, :]
    qt = tl.load(q + qa, mask=row, other=0.0).to(tl.float32) * scale
    see = L - T + t + 1                                # 各能看到几个键
    end = tl.minimum(L, L - T + (tl.program_id(1) + 1) * BQ)
    g = h // group
    m = tl.full((BQ,), LOW, tl.float32)
    s = tl.zeros((BQ,), tl.float32)
    o = tl.zeros((BQ, DIM), tl.float32)
    for start in range(0, end, BL):                    # 看不见的键不用算
        j = start + tl.arange(0, BL)
        addr = j[:, None] * DIM + d[None, :]
        kt = tl.load(k + g * ks + addr, mask=j[:, None] < L, other=0.0)
        vt = tl.load(v + g * vs + addr, mask=j[:, None] < L, other=0.0)
        z = tl.dot(qt, tl.trans(kt.to(tl.float32)))             # (BQ, BL)
        z = tl.where(j[None, :] < see[:, None], z, LOW)
        m_new = tl.maximum(m, tl.max(z, axis=1))
        p = tl.exp(z - m_new[:, None])                 # 看不见的是0
        f = tl.exp(m - m_new)
        s = s * f + tl.sum(p, axis=1)
        o = o * f[:, None] + tl.dot(p, vt.to(tl.float32))       # (BQ, 64)
        m = m_new
    y = o / s[:, None]
    tl.store(out + qa, y.to(q.dtype.element_ty), mask=row)


def attention(q, k, v, scale, length=None, bl=64, bq=32, num_warps=4):
    """q是(H, T, 64)，k、v是(Hkv, L, 64)，可以是KV缓存的切片，返回
    (H, T, 64)。length：decode时放在显存里的缓存长度，这时k、v是整个缓存。
    bl是一块几个键，bq是prefill时一块几个查询。"""
    q = q.contiguous()
    H, T, _ = q.shape
    L, group = k.shape[1], H // k.shape[0]
    out = torch.empty_like(q)
    ks, vs = k.stride(0), v.stride(0)
    if T > 1:
        attn_prefill_kernel[(H, triton.cdiv(T, bq))](
            q, k, v, out, T, L, ks, vs, group, scale, LOW=LOW, BQ=bq, BL=bl,
            DIM=DIM, num_warps=num_warps)
        return out
    S = triton.cdiv(L, bl)                             # 分几段
    part = torch.empty((H, S, DIM + 2), dtype=torch.float32, device=q.device)
    attn_part_kernel[(H, S)](
        q, k, v, part, q if length is None else length, L, S, ks, vs, group,
        scale, LEN_IN_MEM=length is not None, LOW=LOW, BL=bl, DIM=DIM,
        num_warps=num_warps)
    attn_merge_kernel[(H,)](part, out, S, LOW=LOW,
                            BS=triton.next_power_of_2(S), DIM=DIM,
                            num_warps=1)
    return out
