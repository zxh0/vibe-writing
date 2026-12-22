"""每秒生成多少个词元：手写的和编译出来的放在一起比。

    python book/ch14/speed.py --dtype float16

第1章的引擎；torch.compile的几种模式，KV缓存的长度取256和2048（编译过的
注意力每步都要读整个缓存）；手写的CUDA和手写的Triton，都用CUDA Graph。
先生成1个词元（只有prefill），再生成N个，相减除以N - 1，就是decode
每个词元的时间。交替量ROUNDS轮，轮换先后顺序，取中位数。
“首次”是第一次生成8个词元的时间，编译就发生在这里（手写的CUDA kernel事先
编译好，不算在内）。编译的结果会存在磁盘上，前面的脚本编译过同样的图时，
“首次”就短得多，真正的编译时间看compile_time.py。某种写法出错时，打印原因，接着量下一种。
"""

import argparse
import time

import torch

import compiled as C
import model as M
import plain as P
from generate import PROMPT
from gpu import med, pad, sync, us

N = 201
ROUNDS = 5
BOUND = {"float16": 1.145e-3, "float32": 2.290e-3}     # 第3章算出的上限


def timed(gen, ids, n):
    sync("cuda")
    t0 = time.perf_counter()
    gen(ids, n)
    sync("cuda")
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float16")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    dtype, bound = getattr(torch, args.dtype), BOUND[args.dtype]
    ids = P.load_tokenizer().encode(PROMPT).ids
    pm = P.Model(device="cuda", dtype=dtype)
    hm = M.Model(device="cuda", dtype=dtype)
    all_triton = M.TRITON_OPS

    def hand(ops):
        def gen(ids, n):
            M.TRITON_OPS = ops
            return M.generate_graph(hm, ids, n)
        return gen

    hand(set())(ids, 2)                                # CUDA kernel先编译好
    makers = [
        ("第1章的引擎", lambda: lambda ids, n: P.generate(pm, ids, n)),
        ("compile，256", lambda: C.Decoder(pm).generate),
        ("reduce-overhead，256",
         lambda: C.Decoder(pm, "reduce-overhead").generate),
        ("reduce-overhead，2048",
         lambda: C.Decoder(pm, "reduce-overhead", 2048).generate),
        ("max-autotune，256",
         lambda: C.Decoder(pm, "max-autotune").generate),
        ("手写CUDA", lambda: hand(set())),
        ("手写Triton", lambda: hand(all_triton)),
    ]
    gens, first = {}, {}
    for name, make in makers:
        try:
            gen = make()
            first[name] = timed(gen, ids, 8)
            gen(ids, 8)                                # 录图要多跑几步
            gens[name] = gen
        except Exception as e:
            print(f"{name}出错：{type(e).__name__} {str(e)[:300]}")

    per = {name: [] for name in gens}
    names = list(gens)
    for r in range(ROUNDS):
        for k in range(len(names)):                    # 轮换先后顺序
            name = names[(r + k) % len(names)]
            t1 = timed(gens[name], ids, 1)
            per[name].append((timed(gens[name], ids, N) - t1) / (N - 1))

    print(f"cuda，{args.dtype}，提示词{len(ids)}个词元，生成{N}个，"
          f"量{ROUNDS}轮取中位数")
    print(pad("写法", 24) + "    首次    每个词元    最快    最慢  "
          "每秒词元  上限的几倍")
    for name, ts in per.items():
        t = med(ts)
        print(f"{pad(name, 24)}{us(first[name]):>8}{us(t):>12}"
              f"{us(min(ts)):>9}{us(max(ts)):>8}{1 / t:>9.0f}"
              f"{t / bound:>10.1f}")


if __name__ == "__main__":
    main()
