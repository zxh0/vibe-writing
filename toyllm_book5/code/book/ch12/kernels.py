"""把common.cuh和各个.cu文件拼在一起，编译成一个Python能调用的模块。

第一次调用时用torch.utils.cpp_extension.load_inline现场编译，在Colab的T4上
要一分半钟左右；编译结果缓存在~/.cache/torch_extensions下面，同一台机器上
再次运行，源码没变就不用重新编译。
"""

import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
SRC = "\n".join((HERE / f).read_text()
                for f in ("common.cuh", "silu_mul.cu", "rope.cu", "rmsnorm.cu",
                          "softmax.cu", "gemv.cu", "gemm.cu",
                          "attention.cu", "fuse.cu"))

# load_inline要知道哪些C++函数需要暴露给Python，以及它们的声明
DECL = """
torch::Tensor silu(torch::Tensor x, int64_t threads);
std::vector<torch::Tensor> whoami(int64_t n, int64_t threads);
torch::Tensor silu_mul(torch::Tensor gate, torch::Tensor up, int64_t threads,
                       bool twice);
torch::Tensor rope(torch::Tensor x, torch::Tensor cos, torch::Tensor sin,
                   bool exact, bool coalesced, int64_t threads);
torch::Tensor rope_compute(torch::Tensor x, int64_t pos, double theta,
                           int64_t threads);
torch::Tensor noop(torch::Tensor x);
torch::Tensor rms_norm(torch::Tensor x, torch::Tensor w, double eps,
                       int64_t kind, int64_t threads);
torch::Tensor softmax(torch::Tensor x, double scale, int64_t kind,
                      int64_t threads);
torch::Tensor gemv(torch::Tensor x, torch::Tensor W, int64_t kind,
                   int64_t threads);
torch::Tensor gemm(torch::Tensor A, torch::Tensor W, int64_t kind);
torch::Tensor attention(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                        double scale, bool gqa, int64_t chunk, int64_t bq,
                        torch::Tensor length);
torch::Tensor add_rms_norm(torch::Tensor x, torch::Tensor d, torch::Tensor w,
                           double eps, int64_t threads);
torch::Tensor silu_mul_cat(torch::Tensor gu, int64_t threads, bool twice);
"""
FUNCTIONS = ["silu", "whoami", "silu_mul", "rope", "rope_compute", "noop",
             "rms_norm", "softmax", "gemv", "gemm",
             "attention", "add_rms_norm", "silu_mul_cat"]

_module = None
compile_seconds = None


def module():
    global _module, compile_seconds
    if _module is None:
        from torch.utils.cpp_extension import load_inline
        t0 = time.perf_counter()
        _module = load_inline("toyllm_ch12", cpp_sources=DECL,
                              cuda_sources=SRC, functions=FUNCTIONS)
        compile_seconds = time.perf_counter() - t0
    return _module


def silu(x, threads=256):
    return module().silu(x, threads)


def whoami(n, threads):
    return module().whoami(n, threads)


def silu_mul(gate, up, threads=256, twice=False):
    """twice=True：像PyTorch那样舍入两次，结果和F.silu(gate) * up逐位相同。"""
    return module().silu_mul(gate.contiguous(), up.contiguous(), threads,
                             twice)


def rope(x, cos, sin, exact=False, coalesced=True, threads=256):
    """x是(H, T, 64)，可以是转置过来的视图；返回连续的(H, T, 64)。
    exact=True：每一步都像PyTorch那样舍入，结果逐位相同。"""
    return module().rope(x, cos, sin, exact, coalesced, threads)


def rope_compute(x, pos, theta, threads=256):
    """不读cos、sin表，在kernel里按位置pos + t现算角度。"""
    return module().rope_compute(x, pos, theta, threads)


def noop(x):
    return module().noop(x)


KINDS = {"serial": (0, 256), "block": (1, 256), "warp": (2, 128)}


def rms_norm(x, w, eps, kind="warp", threads=None):
    """x是(T, D)，w是(D,)。kind：serial一个线程一行，block一个block一行，
    warp一个warp一行。threads是每个block的线程数，不给就用KINDS里的默认值。"""
    k, default = KINDS[kind]
    return module().rms_norm(x.contiguous(), w, eps, k, threads or default)


SOFTMAX_KINDS = {"three": 0, "unstable": 1, "online": 2}


def softmax(x, scale, kind="online", threads=256):
    """x是注意力分数(H, T, L)，返回同样形状的概率。先乘scale；T > 1时
    第i个查询只看前L - T + i + 1个键。kind：three三遍，unstable三遍但
    不减最大值（会溢出，只用来演示），online在线softmax、读两遍。"""
    return module().softmax(x.contiguous(), scale, SOFTMAX_KINDS[kind],
                            threads)


GEMV_KINDS = {"thread": (0, 256), "warp": (1, 128), "vec": (2, 128)}


def gemv(x, W, kind="vec", threads=None):
    """x是(1, cols)，W是(rows, cols)，返回(1, rows)，和F.linear(x, W)一样。
    kind：thread一个线程一个输出，warp一个warp一个输出，vec一个warp一个
    输出、每次读16字节。threads是每个block的线程数，不给就用默认值。"""
    k, default = GEMV_KINDS[kind]
    return module().gemv(x.contiguous(), W, k, threads or default)


GEMM_KINDS = {"naive": 0, "tiled": 1, "reg": 2, "wmma": 3, "wmma_tiled": 4}


def gemm(x, W, kind="auto"):
    """x是(M, K)，W是(N, K)，返回(M, N)，和F.linear(x, W)一样。kind：naive、
    tiled、reg在CUDA核心上算；wmma、wmma_tiled用Tensor Core，只支持fp16；
    auto：fp16用wmma_tiled，其余用reg。后三种要求M是64的倍数，不够就在
    x下面补0行，算完再切掉。"""
    if kind == "auto":
        kind = "wmma_tiled" if x.dtype == torch.float16 else "reg"
    k = GEMM_KINDS[kind]
    M = x.shape[0]
    Mp = -(-M // 64) * 64 if k >= 2 else M
    if Mp != M:
        x = torch.nn.functional.pad(x, (0, 0, 0, Mp - M))
    return module().gemm(x.contiguous(), W, k)[:M]


NO_LENGTH = None


def attention(q, k, v, scale, gqa=True, chunk=256, bq=64, length=None):
    """q是(H, T, 64)，k、v是(Hkv, L, 64)，可以是KV缓存的切片；返回(H, T, 64)。
    gqa=True：一个block算一组共用键值的查询头，键值只读一遍。decode时每个
    block管chunk个键，L超过chunk就分段算再合起来，chunk=0表示不分段；
    prefill时一个block算bq个查询。length：decode时放在显存里的缓存长度
    （int32），这时k、v传整个缓存，录进CUDA Graph以后长度还能变。"""
    global NO_LENGTH
    if length is None:
        if NO_LENGTH is None or NO_LENGTH.device != q.device:
            NO_LENGTH = torch.empty(0, dtype=torch.int32, device=q.device)
        length = NO_LENGTH
    L = k.shape[1]
    return module().attention(q.contiguous(), k, v, scale, gqa,
                              chunk if chunk > 0 else max(L, 1), bq, length)


def add_rms_norm(x, d, w, eps, threads=256):
    """x += d（原地），返回RMSNorm(x)。和先add、再用block写法的rms_norm
    逐位相同。"""
    return module().add_rms_norm(x, d.contiguous(), w, eps, threads)


def silu_mul_cat(gu, threads=256, twice=False):
    """gu是(T, 2F)，前F列是gate、后F列是up，返回(T, F)。"""
    return module().silu_mul_cat(gu.contiguous(), threads, twice)
