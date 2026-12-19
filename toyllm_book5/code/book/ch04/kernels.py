"""把silu_mul.cu编译成一个Python能调用的模块。

第一次调用时用torch.utils.cpp_extension.load_inline现场编译，在Colab的T4上
要一分钟左右；编译结果缓存在~/.cache/torch_extensions下面，同一台机器上
再次运行，源码没变就不用重新编译。
"""

import time
from pathlib import Path

SRC = Path(__file__).with_name("silu_mul.cu").read_text()

# load_inline要知道哪些C++函数需要暴露给Python，以及它们的声明
DECL = """
torch::Tensor silu(torch::Tensor x, int64_t threads);
std::vector<torch::Tensor> whoami(int64_t n, int64_t threads);
torch::Tensor silu_mul(torch::Tensor gate, torch::Tensor up, int64_t threads,
                       bool twice);
"""

_module = None
compile_seconds = None


def module():
    global _module, compile_seconds
    if _module is None:
        from torch.utils.cpp_extension import load_inline
        t0 = time.perf_counter()
        _module = load_inline("toyllm_ch04", cpp_sources=DECL,
                              cuda_sources=SRC,
                              functions=["silu", "whoami", "silu_mul"])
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
