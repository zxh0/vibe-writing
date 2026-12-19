"""跑一次贪婪生成，并和CPU上fp32的结果逐个词元核对。

    uv run python book/ch01/generate.py                       # CPU, fp32
    python book/ch01/generate.py --device cuda --dtype float16

在别的设备、别的精度上，先在CPU上用fp32生成一遍当答案，再在指定的设备上
生成一遍，看两者从第几个词元开始不同，以及prefill时最后一个位置的logits差多少。
"""

import argparse
import textwrap

import torch

from model import Model, generate, load_tokenizer

PROMPT = "The key to making a program run fast is"


def fold(text, width=78):
    """按空格折行，保留原来的空行，打印出来不超过一行78列。"""
    return "\n".join(textwrap.fill(line, width) if line else ""
                     for line in text.split("\n"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--n", type=int, default=60, help="生成多少个词元")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)

    tok = load_tokenizer()
    prompt_ids = tok.encode(PROMPT).ids
    print(f"提示词  {PROMPT!r}，{len(prompt_ids)}个词元")

    model = Model(device=args.device, dtype=dtype)
    out = generate(model, prompt_ids, args.n)
    print(f"{args.device}，{args.dtype}，生成{args.n}个词元：")
    print(fold(PROMPT + tok.decode(out)))

    if args.device == "cpu" and dtype == torch.float32:
        return
    ref_model = Model(device="cpu", dtype=torch.float32)
    ref = generate(ref_model, prompt_ids, args.n)
    same = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b),
                args.n)
    print(f"\n和CPU上的fp32相比：前{same}个词元相同（共{args.n}个）")

    ids = torch.tensor(prompt_ids)
    a = model.forward(ids.to(args.device), model.new_cache())[-1]
    b = ref_model.forward(ids, ref_model.new_cache())[-1]
    err = (a.float().cpu() - b).abs().max() / b.abs().max()
    print(f"prefill最后一个位置的logits，相对误差 {err:.2e}")


if __name__ == "__main__":
    main()
