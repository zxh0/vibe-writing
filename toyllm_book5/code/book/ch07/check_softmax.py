"""自己写的softmax和PyTorch核对：先看不减最大值会怎样，再比误差。

    python book/ch07/check_softmax.py

一、不减最大值：一行4个分数，从小到大换几组，看三遍的算法减不减最大值
    各算出什么。
二、真实的注意力分数：把提示词喂进模型，记下第0层softmax的输入，
    prefill（9, 128, 128，带因果掩码）和接着decode一步（9, 1, 129），
    fp32和fp16。三种算法：PyTorch原来的写法、三遍、在线。以fp64为准。
"""

import torch

import kernels
import model as M
from generate import PROMPT
from gpu import pad

KINDS = [("三遍", "three"), ("在线", "online")]


def unstable():
    print("一、一行4个分数，fp32，三遍的算法减不减最大值")
    print(pad("分数", 30) + pad("减最大值", 34) + "不减")
    for row in ([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0],
                [80.0, 85.0, 90.0, 95.0], [100.0, 200.0, 300.0, 400.0]):
        x = torch.tensor([[row]], device="cuda")
        a = kernels.softmax(x, 1.0, kind="three")[0, 0].tolist()
        b = kernels.softmax(x, 1.0, kind="unstable")[0, 0].tolist()
        f = lambda v: " ".join(f"{p:.3g}" for p in v)
        print(f"{pad(str(row), 30)}{pad(f(a), 34)}{f(b)}")


def captured(dtype):
    """把第0层的softmax输入记下来：prefill一次，再decode一步。"""
    m = M.Model(device="cuda", dtype=dtype)
    ids = M.load_tokenizer().encode(PROMPT * 20).ids[:128]
    seen, orig = [], M.softmax

    def record(scores, scale):
        seen.append((scores.clone(), scale))
        return orig(scores, scale)

    M.USE_KERNELS, M.softmax = False, record
    cache = m.new_cache()
    m.forward(torch.tensor(ids, device="cuda"), cache)
    m.forward(torch.tensor([42], device="cuda"), cache)
    M.softmax = orig
    n = m.cfg.n_layers
    return seen[0], seen[n]                       # 第0层：prefill、decode


def compare(scores, scale):
    s = scores.double() * scale
    T, L = s.shape[1:]
    if T > 1:
        mask = torch.ones(T, L, dtype=torch.bool, device=s.device)
        s = s.masked_fill(mask.triu(L - T + 1), float("-inf"))
    truth = torch.softmax(s, dim=-1)
    M.USE_KERNELS = False
    ref = M.softmax(scores, scale)
    outs = [("PyTorch", ref)]
    outs += [(name, kernels.softmax(scores, scale, kind=k))
             for name, k in KINDS]
    print(pad("算法", 10) + "和PyTorch不同    平均误差    最大误差  "
          "每行之和离1最远")
    for name, out in outs:
        diff = int((out != ref).sum())
        err = (out.double() - truth).abs()
        rows = (out.double().sum(-1) - 1).abs().max().item()
        print(f"{pad(name, 10)}{diff:>13,}{err.mean().item():>12.2e}"
              f"{err.max().item():>12.2e}{rows:>16.2e}")


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    kernels.module()
    unstable()
    print("\n二、第0层真实的注意力分数")
    for dtype in (torch.float32, torch.float16):
        for name, (scores, scale) in zip(("prefill", "decode"),
                                         captured(dtype)):
            print(f"\n{str(dtype)[6:]}，{name}，{tuple(scores.shape)}，"
                  f"分数（乘scale以后）最大{scores.float().max() * scale:.1f}")
            compare(scores, scale)


if __name__ == "__main__":
    main()
