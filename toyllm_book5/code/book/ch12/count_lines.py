"""同一个算子，CUDA版和Triton版各有多少行代码。不需要GPU。

    python book/ch12/count_lines.py

分成两部分数：kernel本身，和从Python调用它要写的代码（CUDA版是C++的检查、
分配、按精度分派，加上kernels.py里的函数；Triton版是同名的普通函数）。
空行、注释行和Python的文档字符串都不算；CUDA版几个算子公用的
common.cuh和DECL也不算。softmax的CUDA kernel里还带着三遍的写法，
Triton版只数在线的那个kernel。
"""

import ast
import re
from pathlib import Path

from gpu import pad, rpad

HERE = Path(__file__).parent
# 算子：(.cu文件，kernel和它用到的函数，调用部分的C++函数)
OPS = {
    "silu": ("silu_mul.cu", ["silu_kernel"], ["silu"]),
    "silu_mul": ("silu_mul.cu", ["silu_mul_kernel"],
                 ["launch", "silu_mul"]),
    "silu_mul_cat": ("fuse.cu", ["silu_mul_cat_kernel"], ["silu_mul_cat"]),
    "rope": ("rope.cu", ["rotate", "rope_kernel"],
             ["check", "launch_rope", "rope"]),
    "rms_norm": ("rmsnorm.cu", ["normalize", "rms_norm_block_kernel"],
                 ["launch_rms", "rms_norm"]),
    "add_rms_norm": ("fuse.cu", ["add_rms_norm_kernel"], ["add_rms_norm"]),
    "softmax": ("softmax.cu",
                ["warp_max", "block_max", "block_sum", "softmax_kernel"],
                ["launch_softmax", "softmax"]),
}
TRITON_KERNEL = {"softmax": "softmax_online_kernel"}


def count(lines, comment):
    return sum(1 for l in lines
               if l.strip() and not l.strip().startswith(comment))


def cpp_function(src, name):
    """名叫name的C++函数从头到尾的各行，连同前面的template那一行。"""
    lines = src.split("\n")
    head = re.compile(rf"^[\w:<>\s\*]*\b{name}\(")
    i = next(k for k, l in enumerate(lines)
             if head.match(l) and not l.startswith(" "))
    j = i
    while lines[j] != "}" and not lines[j].endswith("; }"):
        j += 1
    if lines[i - 1].startswith("template"):
        i -= 1
    return lines[i:j + 1]


def py_functions(path):
    src = path.read_text()
    lines, out = src.split("\n"), {}
    for f in ast.parse(src).body:
        if isinstance(f, ast.FunctionDef):
            start = min([f.lineno] + [d.lineno for d in f.decorator_list])
            body = lines[start - 1:f.end_lineno]
            if ast.get_docstring(f):
                d = f.body[0]
                body = lines[start - 1:d.lineno - 1] + \
                    lines[d.end_lineno:f.end_lineno]
            out[f.name] = count(body, "#")
    return out


def main():
    cuda_py = py_functions(HERE / "kernels.py")
    tri_py = py_functions(HERE / "triton_kernels.py")
    print(pad("", 16) + rpad("CUDA kernel", 12) + rpad("CUDA调用", 12)
          + rpad("Triton kernel", 15) + rpad("Triton调用", 12))
    total = [0] * 4
    for op, (file, kernel, glue) in OPS.items():
        src = (HERE / file).read_text()
        n = [sum(count(cpp_function(src, f), "//") for f in names)
             for names in (kernel, glue)]
        n[1] += cuda_py[op]
        n += [tri_py[TRITON_KERNEL.get(op, op + "_kernel")], tri_py[op]]
        total = [a + b for a, b in zip(total, n)]
        print(f"{op:<16}{n[0]:>12}{n[1]:>12}{n[2]:>15}{n[3]:>12}")
    print(pad("合计", 16) + f"{total[0]:>12}{total[1]:>12}"
          f"{total[2]:>15}{total[3]:>12}")


if __name__ == "__main__":
    main()
