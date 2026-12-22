"""给第1章的引擎加一句torch.compile，缓存仍然一步比一步长。

    python book/ch14/as_is.py --dtype float16

生成N个词元，每一步记下用了多久、到这一步为止一共编译过几张图。
第1步是prefill，后面每步喂一个词元，KV缓存一步比一步长。编译发生在哪几步，
那几步的时间就特别长。最后和不编译的比稳定以后每步的时间。

先原样编译model.forward。它带着@torch.inference_mode()，在Colab的PyTorch上
会报错，这时打印错误，再拆掉这个装饰器，换成torch.no_grad()重来一次。
"""

import argparse
import time

import torch
from torch._dynamo.utils import counters

import plain as P
from generate import PROMPT
from gpu import med, sync, us

N = 40


def graphs():
    return counters["stats"]["unique_graphs"]


def run(model, forward, ids):
    """返回每一步的(秒数, 编译过的图数)，以及生成的词元。"""
    cache = model.new_cache()
    x = torch.tensor(ids, device=model.device)
    rows, out = [], []
    for _ in range(N):
        sync(model.device)
        t0 = time.perf_counter()
        nxt = int(forward(x, cache)[-1].argmax())
        rows.append((time.perf_counter() - t0, graphs()))
        out.append(nxt)
        x = torch.tensor([nxt], device=model.device)
    return rows, out


def without_inference_mode(m):
    """拆掉forward上的装饰器再编译，用no_grad代替。"""
    fn = torch.compile(P.Model.forward.__wrapped__)

    @torch.no_grad()
    def forward(x, cache):
        return fn(m, x, cache)
    return forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float16")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    m = P.Model(device="cuda", dtype=getattr(torch, args.dtype))
    ids = P.load_tokenizer().encode(PROMPT).ids
    run(m, m.forward, ids)                             # 预热
    base, ref = run(m, m.forward, ids)
    try:
        rows, out = run(m, torch.compile(m.forward), ids)
    except Exception as e:
        print("原样编译model.forward，报错：")
        print("\n".join("  " + l[:76] for l in str(e).splitlines()[:2]))
        print("换成torch.no_grad()再编译：\n")
        torch._dynamo.reset()
        counters.clear()
        rows, out = run(m, without_inference_mode(m), ids)
    print(f"cuda，{args.dtype}，提示词{len(ids)}个词元，生成{N}个")
    print("步    喂几个  缓存长度   不编译     torch.compile   编译过几张图")
    last = 0
    for i, ((a, _), (b, g)) in enumerate(zip(base, rows)):
        if i < 6 or g != last or i == N - 1:           # 其余的步都差不多
            print(f"{i + 1:<6}{len(ids) if i == 0 else 1:>6}"
                  f"{len(ids) + i:>10}{us(a):>10}{us(b):>16}{g:>15}")
        last = g
    print(f"最后10步的中位数：不编译 {us(med([a for a, _ in base[-10:]]))}，"
          f"torch.compile {us(med([b for b, _ in rows[-10:]]))}")
    same = next((i for i, (a, b) in enumerate(zip(ref, out)) if a != b), N)
    print(f"和不编译的相比，前{same}个词元相同（共{N}个）")
    breaks = counters["graph_break"]
    print(f"图断开的原因：{len(breaks)}种")
    for reason, n in list(breaks.items())[:5]:
        print(f"  {n}次  {str(reason).splitlines()[0][:70]}")


if __name__ == "__main__":
    main()
