"""第六章：专家负载不均，以及冗余专家能补回多少。

不跑模型。256个路由专家，每个token选8个，摊到若干张卡上。
每个专家有一个“热度”，一开始按对数正态分布随机给，之后每一步慢慢漂移。
一步里每个专家分到的token数，用期望值加上正态噪声来近似。
一张卡这一步的活儿，是它上面所有专家（副本平分）分到的token数之和；
所有卡都要等最慢的那张，所以一步的时间由最忙的卡决定。
利用率 = 平均每张卡的活儿 / 最忙那张卡的活儿。

四种放法：
  固定放置：专家按编号轮流放，从不调整；
  只重排：每隔REBALANCE步按最近的统计重新放，不复制；
  冗余专家：每隔REBALANCE步复制最热的专家，再重新放；
  冗余但不更新：冗余专家只按开头的统计定一次，之后不再调整。

用法：python3 ep_sim.py
"""
import random

EXPERTS = 256
TOPK = 8
SIGMA = 0.5          # 热度的对数标准差：越大越不均
DRIFT = 0.005        # 每一步热度的对数随机漂移
STEPS = 2000
REBALANCE = 200      # 每隔多少步按统计重新放一次
SEED = 2026


def place(load, gpus, slots, extra):
    """按统计的负载放置专家：复制最热的extra个副本，再贪心装箱。

    slots是每张卡最多能放的专家数。
    返回每张卡上的专家列表，以及每个专家有几个副本。
    """
    copies = [1] * EXPERTS
    for _ in range(extra):
        e = max(range(EXPERTS), key=lambda i: load[i] / copies[i])
        copies[e] += 1
    pieces = []
    for e in range(EXPERTS):
        pieces += [(load[e] / copies[e], e)] * copies[e]
    pieces.sort(reverse=True)
    bins = [[0.0, []] for _ in range(gpus)]
    for w, e in pieces:
        b = min((b for b in bins if len(b[1]) < slots), key=lambda b: b[0])
        b[0] += w
        b[1].append(e)
    return [b[1] for b in bins], copies


def static(gpus):
    """专家按编号轮流放：第e个专家放在第e % gpus张卡上。"""
    return ([list(range(g, EXPERTS, gpus)) for g in range(gpus)],
            [1] * EXPERTS)


def run(gpus, slots, tokens, policy, rng):
    logp = [rng.gauss(0, SIGMA) for _ in range(EXPERTS)]
    seen = [0.0] * EXPERTS
    layout = static(gpus)
    extra = gpus * slots - EXPERTS
    util = 0.0
    for step in range(STEPS):
        if step % REBALANCE == 0 and step > 0:
            if policy == "rearrange":
                layout = place(seen, gpus, slots, 0)
            elif policy == "redundant" or (policy == "frozen"
                                           and step == REBALANCE):
                layout = place(seen, gpus, slots, extra)
            seen = [0.0] * EXPERTS
        logp = [x + rng.gauss(0, DRIFT) for x in logp]
        w = [2.718281828 ** x for x in logp]
        total = sum(w)
        load = []
        for x in w:
            mu = tokens * TOPK * x / total
            load.append(max(0.0, rng.gauss(mu, mu ** 0.5)))
        for e in range(EXPERTS):
            seen[e] += load[e]
        per_gpu, copies = layout
        work = [sum(load[e] / copies[e] for e in es) for es in per_gpu]
        if step >= REBALANCE:          # 前REBALANCE步还没有统计，不计
            util += sum(work) / len(work) / max(work)
    return util / (STEPS - REBALANCE)


POLICIES = {
    "固定放置": "static",
    "只重排": "rearrange",
    "冗余专家": "redundant",
    "冗余但不更新": "frozen",
}
SETUPS = [   # (名字, 卡数, 每卡槽数, 一步的token数)
    ("32卡，每卡9个，一步8192个token", 32, 9, 8192),
    ("144卡，每卡2个，一步8192个token", 144, 2, 8192),
    ("144卡，每卡2个，一步1024个token", 144, 2, 1024),
]


def main():
    print(f"{EXPERTS}个专家，每个token选{TOPK}个，平均利用率（平均卡的活儿/最忙卡的活儿）")
    for title, gpus, slots, tokens in SETUPS:
        print(f"\n{title}（冗余{gpus * slots - EXPERTS}个）")
        for name, policy in POLICIES.items():
            u = run(gpus, slots, tokens, policy, random.Random(SEED))
            pad = 14 - sum(2 if ord(c) > 127 else 1 for c in name)
            print(f"  {name}{' ' * pad}{u:6.1%}")


if __name__ == "__main__":
    main()
