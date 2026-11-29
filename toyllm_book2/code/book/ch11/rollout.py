"""第十一章 · 量正确率：贪婪解码，看最后一个数对不对

第九章rollout.py里的accuracy，多了一个op，加法、减法都能量。这一章
不做强化学习，用不着按组采样，所以只留下贪婪解码这一种。

一批题的提示词要一样长，模型的generate才能B行一起写，所以同一批里的题
两个数的位数都一样（数字是一个一个切的，位数一样，词元数就一样）。
"""

import random

import torch

from arith import make, question, reward
from chat_template import EOT, IM_END

STOP = (IM_END, EOT)


def fixed_problems(digits, n, op="+", seed=1234):
    """每种位数n道固定的题，两个数位数相同。"""
    rng = random.Random(seed)
    return {d: [make(rng, d, d, op) for _ in range(n)] for d in digits}


@torch.no_grad()
def solve(model, chat, problems, op, max_new):
    """一批题，贪婪解码，返回每题的奖励（0或1）。"""
    device = next(model.parameters()).device
    prompts = [chat.prompt([{"role": "user", "content": question(a, b, op)}])
               for a, b in problems]
    assert len({len(p) for p in prompts}) == 1, "同一批的提示词要一样长"
    ids = torch.tensor(prompts, device=device)
    P = ids.shape[1]
    answer = model.generate(ids, max_new, temperature=0, stop=STOP)[:, P:]
    out = []
    for (a, b), row in zip(problems, answer.tolist()):
        cut = [i for i, t in enumerate(row) if t in STOP]
        text = chat.tok.decode(row[:cut[0]] if cut else row)
        out.append(reward(text, a, b, bool(cut), op))
    return out


def accuracy(model, chat, problems, op="+", max_new=24, batch=64):
    """problems是fixed_problems的结果，返回{位数: 正确率}。"""
    was_training = model.training
    model.eval()
    acc = {}
    for d, probs in problems.items():
        right = 0.0
        for i in range(0, len(probs), batch):
            right += sum(solve(model, chat, probs[i:i + batch], op, max_new))
        acc[d] = right / len(probs)
    model.train(was_training)
    return acc
