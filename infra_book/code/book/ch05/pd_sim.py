"""第五章：混部、分块预填充和PD分离的模拟，看有多少请求能达标。

不跑模型。8张卡，每张卡一步一步地算，一步的时间是：
    STEP_BASE（读一遍权重）
  + 这一步要prefill的token数 × PREFILL_COST
  + 这一步在decode的请求的上下文总长 × KV_COST
混部：每张卡既做prefill也做decode。新请求来了，
  prefill优先：下一步就把它的整段提示词算完，正在decode的请求陪着等；
  分块：每一步最多prefill CHUNK个token，剩下的下一步接着算。
分离：P张卡只做prefill，D张卡只做decode，
  prefill算完以后，KV缓存要花TRANSFER_COST × 提示词长度的时间传过去。
达标：首token延迟（TTFT）不超过TTFT_SLO，并且
  宽松的标准：平均每token间隔（TPOT）不超过TPOT_SLO；
  严格的标准：再加上任何两个token之间都不超过GAP_SLO，不许卡顿。

用法：python3 pd_sim.py
"""
import heapq
import random

GPUS = 8
STEP_BASE = 8.0          # 毫秒
PREFILL_COST = 0.04      # 毫秒/token：2000个token的prefill约80毫秒
KV_COST = 0.00004        # 毫秒/token：上下文总长25万时约10毫秒
TRANSFER_COST = 0.0015   # 毫秒/token：2000个token的KV缓存约3毫秒
MAX_BATCH = 128          # 一张卡同时最多放多少个请求
BIG_CHUNK = 16384        # prefill优先时，一步最多prefill多少token
CHUNK = 512              # 分块预填充时，一步最多prefill多少token
TTFT_SLO = 1500.0        # 毫秒
TPOT_SLO = 40.0          # 毫秒
GAP_SLO = 150.0          # 毫秒：任何两个token之间都不能隔得比这更久
SECONDS = 120            # 模拟多少秒的流量
SEED = 2026


class Req:
    def __init__(self, arrive, prompt, output):
        self.arrive, self.prompt, self.output = arrive, prompt, output
        self.done = 0            # 已经prefill了多少token
        self.left = output       # 还要生成多少token
        self.first = self.finish = None
        self.last = None         # 上一个token吐出的时间
        self.gap = 0.0           # 最长的一次token间隔


class Gpu:
    def __init__(self, chunk, decode=True):
        self.chunk, self.decode = chunk, decode
        self.waiting, self.running = [], []
        self.busy = False

    def load(self):
        return len(self.waiting) + len(self.running)


class Sim:
    def __init__(self, n_prefill, chunk):
        """n_prefill为0表示混部，否则前n_prefill张卡只做prefill。"""
        self.events, self.seq = [], 0
        self.split = n_prefill > 0
        if self.split:
            self.pgpus = [Gpu(BIG_CHUNK, decode=False)
                          for _ in range(n_prefill)]
            self.dgpus = [Gpu(0) for _ in range(GPUS - n_prefill)]
        else:
            self.pgpus = self.dgpus = [Gpu(chunk) for _ in range(GPUS)]

    def push(self, t, kind, *args):
        heapq.heappush(self.events, (t, self.seq, kind, args))
        self.seq += 1

    def kick(self, gpu, now):
        if gpu.busy or not (gpu.waiting or gpu.running):
            return
        budget, prefill = gpu.chunk, []
        room = MAX_BATCH - len(gpu.running)
        for r in gpu.waiting:
            if budget <= 0 or room <= 0:
                break
            n = min(budget, r.prompt - r.done)
            prefill.append((r, n))
            budget -= n
            room -= 1
        decoding = gpu.running[:MAX_BATCH]
        ctx = sum(r.prompt + r.output - r.left for r in decoding)
        cost = (STEP_BASE + sum(n for _, n in prefill) * PREFILL_COST
                + ctx * KV_COST)
        gpu.busy = True
        self.push(now + cost, "step", gpu, prefill, decoding)

    def step_done(self, now, gpu, prefill, decoding):
        gpu.busy = False
        for r in decoding:
            r.gap = max(r.gap, now - r.last)
            r.last = now
            r.left -= 1
            if r.left == 0:
                r.finish = now
        gpu.running = [r for r in gpu.running if r.left > 0]
        for r, n in prefill:
            r.done += n
            if r.done < r.prompt:
                continue
            gpu.waiting.remove(r)
            r.first = r.last = now         # prefill的最后一步吐出第一个token
            r.left -= 1
            if r.left == 0:
                r.finish = now
            elif self.split:
                self.push(now + r.prompt * TRANSFER_COST, "join", r)
            else:
                gpu.running.append(r)
        self.kick(gpu, now)

    def run(self, reqs):
        for r in reqs:
            self.push(r.arrive, "arrive", r)
        while self.events:
            now, _, kind, args = heapq.heappop(self.events)
            if kind == "arrive":
                gpu = min(self.pgpus, key=Gpu.load)
                gpu.waiting.append(args[0])
                self.kick(gpu, now)
            elif kind == "join":
                gpu = min(self.dgpus, key=Gpu.load)
                gpu.running.append(args[0])
                self.kick(gpu, now)
            else:
                self.step_done(now, *args)
        return reqs


def workload(rate, rng):
    reqs, t = [], 0.0
    while t < SECONDS * 1000:
        t += rng.expovariate(rate / 1000)
        prompt = min(16000, max(16, int(rng.lognormvariate(7.3, 0.9))))
        output = min(2000, max(2, int(rng.lognormvariate(5.2, 0.8))))
        reqs.append(Req(t, prompt, output))
    return reqs


def attainment(reqs):
    loose = strict = 0
    for r in reqs:
        ttft = r.first - r.arrive
        tpot = (r.finish - r.first) / (r.output - 1)
        ok = ttft <= TTFT_SLO and tpot <= TPOT_SLO
        loose += ok
        strict += ok and r.gap <= GAP_SLO
    return loose / len(reqs), strict / len(reqs)


CONFIGS = {
    "混部，prefill优先": (0, BIG_CHUNK),
    "混部，分块预填充": (0, CHUNK),
    "分离，2P+6D": (2, 0),
    "分离，3P+5D": (3, 0),
    "分离，4P+4D": (4, 0),
}
RATES = [10, 20, 30, 40, 50]   # 每秒多少个请求


def table(title, results):
    print(title)
    print(" " * 18 + "".join(f"{r:>7}/s" for r in RATES))
    for name, row in results.items():
        pad = 18 - sum(2 if ord(c) > 127 else 1 for c in name)
        print(name + " " * pad + "".join(f"{a:>9.1%}" for a in row))


def main():
    loose, strict = {}, {}
    for name, (p, chunk) in CONFIGS.items():
        loose[name], strict[name] = [], []
        for rate in RATES:
            reqs = workload(rate, random.Random(SEED))
            a, b = attainment(Sim(p, chunk).run(reqs))
            loose[name].append(a)
            strict[name].append(b)
    print(f"{GPUS}张卡，达标的请求占比，按每秒请求数")
    table(f"\n宽松：TTFT≤{TTFT_SLO:.0f}毫秒，平均TPOT≤{TPOT_SLO:.0f}毫秒", loose)
    table(f"\n严格：再加上任何两个token之间≤{GAP_SLO:.0f}毫秒", strict)


if __name__ == "__main__":
    main()
