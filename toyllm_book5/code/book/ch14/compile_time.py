"""编译一次要多久。

    python book/ch14/compile_time.py

编译器把结果存在磁盘上，下次遇到同样的图直接拿来用。这里给每种模式一个
空的缓存目录，在新的进程里跑两次：第一次从头编译，第二次用得上缓存。
量的是第一次生成8个词元的时间，fp16，KV缓存长256。
"""

import os
import subprocess
import sys
import tempfile
import time

import torch

from gpu import pad

LIMIT = 900             # 一次最多等这么多秒
MODES = ["default", "reduce-overhead", "max-autotune"]


def child(mode):
    import compiled as C
    import plain as P
    from generate import PROMPT
    m = P.Model(device="cuda", dtype=torch.float16)
    ids = P.load_tokenizer().encode(PROMPT).ids
    P.generate(m, ids, 8)                              # 预热，不含编译
    dec = C.Decoder(m, None if mode == "default" else mode)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dec.generate(ids, 8)
    torch.cuda.synchronize()
    print(f"RESULT {time.perf_counter() - t0:.1f}")


def measure(mode, cache):
    """在新的进程里量一次，返回秒数；出错或超时就返回原因。"""
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache,
               TRITON_CACHE_DIR=os.path.join(cache, "triton"))
    # 输出写进文件，不用管道：编译器会另开进程，管道可能等不到结束
    with tempfile.TemporaryFile("w+") as f:
        try:
            subprocess.run([sys.executable, __file__, mode], env=env,
                           stdout=f, stderr=subprocess.STDOUT, timeout=LIMIT)
        except subprocess.TimeoutExpired:
            return f"超过{LIMIT}秒，放弃"
        f.seek(0)
        text = f.read()
    for line in text.splitlines():
        if line.startswith("RESULT"):
            return f"{float(line.split()[1]):>7.1f}s"
    return "出错：\n" + text[-600:]


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    if len(sys.argv) > 1:
        return child(sys.argv[1])
    print("fp16，第一次生成8个词元的时间，每量完一次打印一行", flush=True)
    for mode in MODES:
        with tempfile.TemporaryDirectory() as d:
            for what in ("从头编译", "磁盘上有缓存"):
                print(f"{pad(mode, 18)}{pad(what, 14)}{measure(mode, d)}",
                      flush=True)


if __name__ == "__main__":
    main()
