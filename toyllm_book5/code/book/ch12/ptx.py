"""打开Triton编译出的PTX，看它替我们做了什么。

    python book/ch12/ptx.py

PTX是GPU的汇编。每个kernel各编译一次，在PTX里数几类指令：一次读16字节的
load（合并访存、向量化）、warp里的shuffle和共享内存加同步（归约）、
FMA，以及exp和除法用的近似指令。最后印出silu的PTX里的主要指令。
"""

import os
import re
import tempfile
from pathlib import Path

CACHE = tempfile.mkdtemp()
os.environ["TRITON_CACHE_DIR"] = CACHE                 # 要在导入之前设

import torch

try:
    import triton_kernels as tk
except ImportError:
    raise SystemExit("没有Triton")

from gpu import pad, rpad

COUNTS = [("全局load", r"\bld\.global"),
          ("16字节的", r"\bld\.global\S*\.(v4\.\w32|v2\.\w64|\w128)|"
                    r"\bld\.global\S*\.v8"),
          ("shuffle", r"\bshfl"),
          ("共享内存", r"\b(ld|st)\.shared"),
          ("同步", r"\bbar\.sync|\bbarrier\.sync"),
          ("FMA", r"\bfma\."),
          ("近似exp", r"\bex2\.approx"),
          ("近似除法", r"\bdiv\.(full|approx)|\brcp\.approx")]


def launch_all():
    x = torch.randn(4096, device="cuda")
    q = torch.randn(9, 128, 64, device="cuda")
    cos = torch.randn(128, 64, device="cuda")
    h = torch.randn(4, 576, device="cuda")
    tk.silu(x)
    tk.silu_mul(x, x)
    tk.rope(q, cos, cos)
    tk.rope(q, cos, cos, swapped=True)
    tk.rms_norm(h, h[0], 1e-5)
    tk.softmax(q, 0.125, kind="one")
    tk.softmax(q, 0.125)


def body(ptx):
    """函数体里的指令：去掉声明、标号、注释和调试信息。"""
    out = []
    for line in ptx.split("\n"):
        line = line.split("//")[0].strip()
        if line.endswith(";") and not line.startswith("."):
            out.append(line)
    return out


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    launch_all()
    files = sorted(Path(CACHE).rglob("*.ptx"))
    if not files:
        print("缓存目录里没有.ptx，只有这些文件：")
        for f in sorted(Path(CACHE).rglob("*"))[:40]:
            print(" ", f.relative_to(CACHE))
        return
    print("fp32，每个kernel的PTX里各类指令的条数")
    print(pad("", 24) + rpad("总数", 6)
          + "".join(rpad(n, 10) for n, _ in COUNTS))
    for f in files:
        code = body(f.read_text())
        text = "\n".join(code)
        print(f"{f.stem[:23]:<24}{len(code):>6}" + "".join(
            f"{len(re.findall(p, text)):>10}" for _, p in COUNTS))
    silu = next((f for f in files if f.stem.startswith("silu_kernel")), None)
    if silu:
        code = body(silu.read_text())
        print(f"\nsilu的PTX，一共{len(code)}条，前60条：")
        print("\n".join("  " + l for l in code[:60]))


if __name__ == "__main__":
    main()
