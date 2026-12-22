"""一步decode，编译前后各启动了哪些kernel。

    python book/ch14/trace_step.py --dtype float16 --json trace.json

三种写法：第1章的引擎原样跑；torch.compile编译过的（模式由--mode给，
不给就是默认的）；第11章手工融合的
（全用CUDA）。用profiler按先后顺序记下GPU上的每个kernel，先按名字归类
计数，再列出中间一层的kernel。--json存下完整的顺序，画图用。
"""

import argparse
import collections
import json
import re

import torch
from torch.profiler import ProfilerActivity, profile

import compiled as C
import model as M
import plain as P
from generate import PROMPT


def kernels(step):
    """跑一步，按开始时间返回GPU上的事件名（kernel和拷贝）。"""
    for _ in range(5):
        step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    cuda = torch.autograd.DeviceType.CUDA
    ev = [e for e in prof.events() if e.device_type == cuda]
    return [e.name for e in sorted(ev, key=lambda e: e.time_range.start)]


def short(name):
    """去掉返回类型、命名空间、模板和参数，Inductor的名字去掉末尾编号。"""
    name = re.sub(r"\(anonymous namespace\)::", "", name)
    # PyTorch逐元素的kernel都叫一个名字，真正做什么写在模板参数里
    fn = re.findall(r"\w+Functor|\w+(?=\(at::TensorIterator)", name)
    if "gemvx::kernel" in name:                    # cuBLAS的矩阵乘向量
        return "gemvx::kernel"
    base = re.split(r"[<(]", re.sub(r"^void ", "", name))[0].split("::")[-1]
    base = re.sub(r"_\d+$", "", base)
    if fn and fn[-1] != base:
        base += f" [{fn[-1]}]"
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--mode", help="torch.compile的模式")
    ap.add_argument("--json")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    dtype = getattr(torch, args.dtype)
    ids = P.load_tokenizer().encode(PROMPT).ids
    x = torch.tensor(ids, device="cuda")
    one = torch.tensor([42], device="cuda")

    def plain_step(m):
        cache = m.new_cache()
        m.forward(x, cache)

        def step():
            cache.length = len(ids)
            m.forward(one, cache)
        return step

    res = {}
    pm = P.Model(device="cuda", dtype=dtype)
    res["第1章的引擎"] = kernels(plain_step(pm))
    dec = C.Decoder(pm, args.mode)
    dec.prefill(ids)

    @torch.no_grad()
    def compiled_step():
        torch.compiler.cudagraph_mark_step_begin()
        dec.step(pm, dec.cache, one, dec.pos)
    res["torch.compile"] = kernels(compiled_step)
    M.TRITON_OPS = set()
    res["手工融合"] = kernels(plain_step(M.Model(device="cuda", dtype=dtype)))

    print(f"cuda，{args.dtype}，decode一步")
    for name, ks in res.items():
        print(f"\n{name}：{len(ks)}个")
        for k, n in collections.Counter(map(short, ks)).most_common():
            print(f"{n:>6}  {k[:70]}")
    for name, ks in res.items():
        per = round(len(ks) / 30)
        mid = len(ks) // 2
        print(f"\n{name}，中间的{per}个，差不多是一层")
        for k in ks[mid - per // 2:mid - per // 2 + per]:
            print(f"        {short(k)[:70]}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
