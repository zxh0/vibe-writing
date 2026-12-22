"""打开torch.compile生成的代码。

    python book/ch14/show_code.py

编译器（Inductor）把生成的Python文件存在缓存目录里，每张图一个文件，
kernel的源代码是文件里的一个字符串。这里把几个小函数各编译一次，用一步
decode时的形状（fp16），打印每个kernel的名字、长度，以及silu_mul、rms_norm
和“残差加法接RMSNorm”的完整代码。
"""

import os
import re
import tempfile
from pathlib import Path

CACHE = tempfile.mkdtemp()
os.environ["TORCHINDUCTOR_CACHE_DIR"] = CACHE          # 要在导入之前设

import torch

import compiled as C
import plain as P

KERNEL = re.compile(
    r"async_compile\.triton\(\s*['\"](\w+)['\"],\s*r?('''|\"\"\")(.*?)\2", re.S)
FULL = {"silu_mul", "rms_norm", "add + rms_norm"}      # 打印完整代码的


def kernels_in(text):
    """一个文件里的kernel：[(名字, 源代码)]，去掉重复的。"""
    return list({m[0]: m[2].strip("\n") for m in
                 KERNEL.findall(text)}.items())


def new_files(seen):
    """缓存目录里新出现的、带kernel的Python文件，返回它们的内容。"""
    out = []
    for f in sorted(Path(CACHE).rglob("*.py")):
        if f not in seen:
            seen.add(f)
            text = f.read_text()
            if KERNEL.search(text):
                out.append(text)
    return out


def body(src):
    """从@triton.jit开始的部分，去掉空行。"""
    lines = [l for l in src.split("\n") if l.strip()]
    start = next((i for i, l in enumerate(lines) if "@triton.jit" in l), 0)
    return lines[start:]


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    half = dict(device="cuda", dtype=torch.float16)
    x, w = torch.randn(1, 576, **half), torch.randn(576, **half)
    g, u = torch.randn(1, 1536, **half), torch.randn(1, 1536, **half)
    q, cos = torch.randn(9, 1, 64, **half), torch.randn(1, 64, **half)
    k, v = torch.randn(3, 256, 64, **half), torch.randn(3, 256, 64, **half)
    pos = torch.tensor([100], device="cuda")
    items = [
        ("silu_mul", P.silu_mul, (g, u)),
        ("rope", P.rope, (q, cos, cos)),
        ("rms_norm", lambda x, w: P.rms_norm(x, w, 1e-5), (x, w)),
        ("add + rms_norm",
         lambda x, h, w: P.rms_norm(P.add(x, h), w, 1e-5), (x, x + 1, w)),
        ("attention", C.attention, (q, k, v, pos)),
    ]
    seen, full = set(), []
    print("fp16，一步decode的形状，每个函数单独编译")
    for name, fn, args in items:
        with torch.no_grad():
            torch.compile(fn)(*args)
        texts = new_files(seen)
        found = [kv for t in texts for kv in kernels_in(t)]
        calls = sum(len(re.findall(r"extern_kernels\.\w*mm\w*\(", t))
                    for t in texts)
        print(f"\n{name}：{len(found)}个Triton kernel，"
              f"{calls}次调用现成的矩阵乘法")
        for kname, src in found:
            print(f"  {kname}  {len(body(src))}行")
        if name in FULL:
            full += [(name, *kv) for kv in found]
    if not full:
        print("\n没有找到生成的代码，缓存目录里有：")
        for f in sorted(Path(CACHE).rglob("*"))[:40]:
            print(" ", f.relative_to(CACHE))
    for name, kname, src in full:
        print(f"\n{'-' * 20} {name}：{kname} {'-' * 20}")
        print("\n".join(body(src)))


if __name__ == "__main__":
    main()
