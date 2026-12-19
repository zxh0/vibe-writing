"""和transformers核对：同一份权重、同一段提示词，logits和生成的文字都要对上。

    uv run python book/ch01/check_hf.py

只在本地的CPU上跑，用fp32。transformers只出现在这个脚本里，引擎本身不用它。
"""

import torch
from transformers import AutoModelForCausalLM

from generate import PROMPT, fold
from model import MODEL_DIR, Model, generate, load_tokenizer

N = 60


def main():
    tok = load_tokenizer()
    prompt_ids = tok.encode(PROMPT).ids
    ids = torch.tensor(prompt_ids)

    ours = Model()
    hf = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.float32, attn_implementation="eager")
    hf.eval()

    a = ours.forward(ids, ours.new_cache())
    with torch.no_grad():
        b = hf(ids[None]).logits[0]
    err = (a - b).abs().max() / b.abs().max()
    print(f"prefill的logits，{tuple(a.shape)}，相对误差 {err:.2e}")

    out = generate(ours, prompt_ids, N)
    with torch.no_grad():
        ref = hf.generate(ids[None], max_new_tokens=N, do_sample=False,
                          eos_token_id=None)[0, len(prompt_ids):].tolist()
    print(f"贪婪生成{N}个词元：{'完全相同' if out == ref else '不同'}")
    print(fold(PROMPT + tok.decode(out)))
    assert err < 1e-5 and out == ref


if __name__ == "__main__":
    main()
