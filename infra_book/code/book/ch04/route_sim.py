"""第四章：几种路由策略的模拟，看缓存命中率和排队时间。

不跑模型。WORKERS台机器，每台有一个按LRU淘汰的前缀缓存，
每一步（tick）能处理CAPACITY个token的工作量。
请求来自很多段多轮对话：开头是所属应用的系统提示词，
后面是这段对话之前的全部轮次，每一轮在上一轮的基础上追加。
一个请求的工作量 = 没命中缓存的输入token + 输出token × OUT_COST。
排队时间 = 请求到达时，那台机器上还没做完的工作量 ÷ CAPACITY。

用法：python3 route_sim.py
"""
import random
from collections import OrderedDict

WORKERS = 8
CAPACITY = 2500          # 每台机器每一步能做的工作量
CACHE = 150_000          # 每台机器能缓存多少个token
SYS_LEN = 3000           # 系统提示词长度
TURN_LEN = 500           # 每一轮新增的输入长度
OUT_LEN = 300            # 每个请求的输出长度
OUT_COST = 4             # 一个输出token的工作量相当于几个输入token
TICKS = 20_000
GAP = 4                  # 平均每隔多少步来一段新对话
AGENT_SHARE = 0.01       # 其中有多少是Agent
SEED = 2026


class Worker:
    def __init__(self):
        self.cache = OrderedDict()   # 前缀 -> 这一段的token数
        self.size = 0                # 缓存里一共多少个token
        self.backlog = 0.0           # 还没做完的工作量

    def match(self, prefix):
        """最长能命中多少个token。"""
        hit = 0
        for i in range(1, len(prefix) + 1):
            if prefix[:i] not in self.cache:
                break
            hit += prefix[i - 1][1]
        return hit

    def serve(self, prefix):
        hit = self.match(prefix)
        for i in range(1, len(prefix) + 1):
            key = prefix[:i]
            if key not in self.cache:
                self.cache[key] = prefix[i - 1][1]
                self.size += prefix[i - 1][1]
            self.cache.move_to_end(key)
        while self.size > CACHE:
            self.size -= self.cache.popitem(last=False)[1]
        return hit


def workload(rng):
    """生成(到达时间, 会话号, 前缀)的列表，前缀是若干段(名字, 长度)。"""
    events = []
    apps = [f"app{i}" for i in range(6)]
    weights = [1 / (i + 1) for i in range(6)]   # 有的应用热，有的冷
    t, sid = 0.0, 0
    while t < TICKS:
        t += rng.expovariate(1 / GAP)            # 平均每GAP步来一段新对话
        app = rng.choices(apps, weights)[0]
        if rng.random() < AGENT_SHARE:           # Agent：轮数多，间隔短
            turns, think = rng.randint(100, 300), 3
        else:                                    # 人：轮数少，想一想再问
            turns, think = max(1, int(rng.lognormvariate(1.8, 0.8))), 60
        prefix = ((app, SYS_LEN),)
        at = t
        for k in range(turns):
            prefix = prefix + ((f"s{sid}t{k}", TURN_LEN),)
            events.append((at, sid, prefix))
            at += rng.expovariate(1 / think)
        sid += 1
    return sorted(e for e in events if e[0] < TICKS)


def least(workers, cands):
    return min(cands, key=lambda i: workers[i].backlog)


def two_choices(workers, rng):
    return least(workers, rng.sample(range(WORKERS), 2))


def policy_random(workers, sid, prefix, rng):
    return rng.randrange(WORKERS)


def policy_power_of_two(workers, sid, prefix, rng):
    return two_choices(workers, rng)


def policy_sticky(workers, sid, prefix, rng):
    return hash(sid) % WORKERS


def policy_cache(workers, sid, prefix, rng):
    """命中最长的那台；命中太短就退回二选一。"""
    hits = [w.match(prefix) for w in workers]
    best = max(range(WORKERS), key=lambda i: (hits[i], -workers[i].backlog))
    return best if hits[best] >= 1024 else two_choices(workers, rng)


def policy_cache_balanced(workers, sid, prefix, rng):
    """同上，但那台机器积压太多时，让给最空的那台。"""
    best = policy_cache(workers, sid, prefix, rng)
    idle = least(workers, range(WORKERS))
    b, a = workers[best].backlog, workers[idle].backlog
    if b > 2 * a and b > a + 4 * CAPACITY:
        return idle
    return best


POLICIES = {
    "随机": policy_random,
    "二选一": policy_power_of_two,
    "按会话固定": policy_sticky,
    "缓存优先": policy_cache,
    "缓存+均衡": policy_cache_balanced,
}


def simulate(events, policy, seed):
    rng = random.Random(seed)
    workers = [Worker() for _ in range(WORKERS)]
    now = 0.0
    prompt = hit = work = 0
    waits = []
    for at, sid, prefix in events:
        for w in workers:                      # 时间流逝，积压减少
            w.backlog = max(0.0, w.backlog - (at - now) * CAPACITY)
        now = at
        i = policy(workers, sid, prefix, rng)
        w = workers[i]
        waits.append(w.backlog / CAPACITY)
        length = sum(n for _, n in prefix)
        h = w.serve(prefix)
        prompt += length
        hit += h
        w.backlog += (length - h) + OUT_LEN * OUT_COST
        work += (length - h) + OUT_LEN * OUT_COST
    waits.sort()
    busy = work / (now * WORKERS * CAPACITY)
    return (hit / prompt, busy, sum(waits) / len(waits),
            waits[len(waits) * 99 // 100])


def main():
    events = workload(random.Random(SEED))
    print(f"{len(events):,}个请求，{WORKERS}台机器")
    print("策略        缓存命中率    忙碌程度    平均排队     P99排队")
    for name, policy in POLICIES.items():
        rate, busy, mean, p99 = simulate(events, policy, SEED)
        pad = 12 - 2 * len(name)
        print(f"{name}{' ' * pad}{rate:>8.1%}{busy:>12.1%}"
              f"{mean:>10.1f}步{p99:>10.1f}步")


if __name__ == "__main__":
    main()
