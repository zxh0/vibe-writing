"""第十一章 · 核对LoRA：刚挂上不变、只有A和B在学、合并前后一样

    1. 刚挂上LoRA，B是0，logits和原来的模型逐位相同。
    2. 训几步：基座的权重一个数都没变，有梯度的只有A和B。
    3. 存盘再读回来：只存A和B，挂到一个新读进来的基座上，logits逐位相同。
    4. 合并：把BA加回W，换回普通的线性层，logits和合并前只差舍入误差。

用第七章的SFT模型当基座，随机的词元当数据，在CPU上几秒钟。

运行：
    cd code
    uv run python book/ch11/check_lora.py
"""

import argparse
import copy
import tempfile
from pathlib import Path

import torch

from config import CODE
from export import load
from lora import (add_lora, count_trainable, load_adapter, lora_layers,
                  merge_lora, save_adapter)

BASE = CODE / "runs" / "sft" / "model"


def rel_err(a, b):
    return ((a - b).norm() / b.norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=BASE)
    args = ap.parse_args()
    torch.manual_seed(0)
    base = load(args.base).eval()
    x = torch.randint(0, 8192, (4, 64))
    ref = base(x)[0]

    model = add_lora(copy.deepcopy(base))
    same = torch.equal(model(x)[0], ref)
    n_base = sum(p.numel() for p in base.parameters())
    n_lora = count_trainable(model)
    print(f"1. 刚挂上LoRA，logits和原来逐位相同：{same}")
    print(f"   换掉了{len(lora_layers(model))}个线性层，可训练参数 "
          f"{n_lora:,} 个，是基座{n_base:,}个的{n_lora / n_base:.2%}")

    opt = torch.optim.AdamW([p for p in model.parameters()
                             if p.requires_grad], lr=1e-2)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    for _ in range(5):
        y = torch.randint(0, 8192, (4, 64))
        opt.zero_grad()
        model(x, y)[1].backward()
        opt.step()
    after = model.state_dict()
    changed = sorted({k.rsplit(".", 1)[1] for k in after
                      if not torch.equal(after[k], before[k])})
    print(f"2. 训了5步，变了的参数：{changed}")
    lora_logits = model(x)[0].detach()
    print(f"   logits和原来的相对差 {rel_err(lora_logits, ref):.3f}")

    with tempfile.TemporaryDirectory() as tmp:
        save_adapter(model, Path(tmp))
        size = (Path(tmp) / "adapter.safetensors").stat().st_size
        reloaded = load_adapter(load(args.base).eval(), Path(tmp))
        same = torch.equal(reloaded(x)[0], lora_logits)
    print(f"3. 只存A和B，{size:,} 字节；读回来挂上，logits逐位相同：{same}")

    merged = merge_lora(model)
    err = rel_err(merged(x)[0].detach(), lora_logits)
    plain = not lora_layers(merged)
    print(f"4. 合并以后没有LoRA层了：{plain}，logits和合并前的"
          f"相对误差 {err:.1e}")


if __name__ == "__main__":
    main()
