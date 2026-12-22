"""编译以后，生成的文字还一样吗？

    python book/ch14/check_engine.py

fp32和fp16，每种写法生成60个词元，看和CPU上的fp32、和GPU上第1章的引擎
各有前几个相同；再比decode第一步的logits，和第1章的引擎差多少。
“不编译”是compiled.py里改成静态形状的那一步，但没有编译。
"""

import torch

import compiled as C
import plain as P
from generate import PROMPT
from gpu import pad

N = 60


def same_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))


def main():
    if not torch.cuda.is_available():
        print("没有CUDA")
        return
    ids = P.load_tokenizer().encode(PROMPT).ids
    cpu = P.generate(P.Model(device="cpu", dtype=torch.float32), ids, N)
    print(f"生成{N}个词元；logits是decode第一步的，和第1章的引擎比")
    print("精度     写法              和CPU fp32相同  和第1章相同  "
          "logits最大差")
    for dtype in (torch.float32, torch.float16):
        m = P.Model(device="cuda", dtype=dtype)
        ref = P.generate(m, ids, N)
        cache = m.new_cache()
        first = m.forward(torch.tensor(ids, device="cuda"), cache)[-1].argmax()
        want = m.forward(first.view(1), cache)[-1].float()
        print(f"{str(dtype)[6:]:<9}{pad('第1章的引擎', 19)}"
              f"{same_prefix(ref, cpu):>12}{N:>13}{'-':>14}")
        for name, mode in (("静态形状，不编译", "eager"),
                           ("torch.compile", None),
                           ("reduce-overhead", "reduce-overhead")):
            dec = C.Decoder(m, mode)
            out = dec.generate(ids, N)
            dec.prefill(ids)
            diff = (dec.decode()[-1].float() - want).abs().max().item()
            print(f"{str(dtype)[6:]:<9}{pad(name, 19)}"
                  f"{same_prefix(out, cpu):>12}{same_prefix(out, ref):>13}"
                  f"{diff:>14.3e}")


if __name__ == "__main__":
    main()
