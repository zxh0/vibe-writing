"""矩阵乘法和注意力，CUDA版和Triton版各有多少行代码。不需要GPU。

    python book/ch13/count_lines.py

数法和第12章一样：kernel本身，和从Python调用它要写的代码，空行、注释和
文档字符串不算。每个算子只数引擎里用得上的kernel：gemv是向量化的那个；
gemm的CUDA版是fp32用的两级分块和fp16用的Tensor Core分块两个，Triton版
只有一个；注意力是decode、合并、prefill三个。
"""

import ast
import re
from pathlib import Path

from gpu import pad, rpad

HERE = Path(__file__).parent
# 算子：(.cu文件，kernel和它用到的函数，调用部分的C++函数，Triton的kernel)
OPS = {
    "gemv": ("gemv.cu", ["gemv_vec_kernel"], ["launch_gemv", "gemv"],
             ["gemv_kernel"]),
    "gemm": ("gemm.cu", ["gemm_reg_kernel", "gemm_wmma_tiled_kernel"],
             ["launch_cuda_core", "gemm"], ["gemm_kernel"]),
    "attention": ("attention.cu",
                  ["attn_decode_kernel", "attn_combine_kernel",
                   "attn_prefill_kernel"],
                  ["launch_attention", "attention"],
                  ["attn_part_kernel", "attn_merge_kernel",
                   "attn_prefill_kernel"]),
}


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
    tri_py = py_functions(HERE / "triton_matmul.py")
    print(pad("", 16) + rpad("CUDA kernel", 12) + rpad("CUDA调用", 12)
          + rpad("Triton kernel", 15) + rpad("Triton调用", 12))
    total = [0] * 4
    for op, (file, kernel, glue, tri) in OPS.items():
        src = (HERE / file).read_text()
        n = [sum(count(cpp_function(src, f), "//") for f in names)
             for names in (kernel, glue)]
        n[1] += cuda_py[op]
        n += [sum(tri_py[k] for k in tri), tri_py[op]]
        total = [a + b for a, b in zip(total, n)]
        print(f"{op:<16}{n[0]:>12}{n[1]:>12}{n[2]:>15}{n[3]:>12}")
    print(pad("合计", 16) + f"{total[0]:>12}{total[1]:>12}"
          f"{total[2]:>15}{total[3]:>12}")


if __name__ == "__main__":
    main()
