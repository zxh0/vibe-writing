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


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    if len(sys.argv) > 1:
        return child(sys.argv[1])
    print("fp16，第一次生成8个词元的秒数")
    print("模式                 从头编译   磁盘上有缓存")
    for mode in MODES:
        ts = []
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=d,
                       TRITON_CACHE_DIR=os.path.join(d, "triton"))
            for _ in range(2):
                p = subprocess.run([sys.executable, __file__, mode], env=env,
                                   capture_output=True, text=True)
                t = [l.split()[1] for l in p.stdout.splitlines()
                     if l.startswith("RESULT")]
                ts.append(t[0] if t else "出错")
                if not t:
                    print(p.stderr[-600:])
        print(f"{mode:<20}{ts[0]:>9}{ts[1]:>15}", flush=True)


if __name__ == "__main__":
    main()
