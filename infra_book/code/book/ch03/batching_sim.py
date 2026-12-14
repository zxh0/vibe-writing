"""第三章：静态批处理和连续批处理的模拟。

不跑模型，只数“格子”：一张卡一步能同时算SLOTS个请求的一个token，
每个请求要生成若干个token。两种调度方式：
  静态：凑满一批一起开始，等这一批里最长的那个生成完，再换下一批；
  连续：每一步都检查，谁生成完了就立刻把空出来的位置让给排队的请求。
为了简单，prefill不计时间，所有请求一开始就都在排队。

用法：python3 batching_sim.py
"""
import random

SLOTS = 32       # 一批最多同时算多少个请求
N = 2000         # 一共多少个请求
SEED = 2026


def static(lengths):
    steps = 0
    finish = []
    for i in range(0, len(lengths), SLOTS):
        batch = lengths[i:i + SLOTS]
        finish += [steps + n for n in batch]
        steps += max(batch)       # 等最长的那个生成完
    return steps, finish


def continuous(lengths):
    queue = list(lengths)
    running = []                  # 每个请求还剩多少个token
    steps = 0
    finish = []
    while queue or running:
        while queue and len(running) < SLOTS:
            running.append(queue.pop(0))
        steps += 1
        running = [n - 1 for n in running]
        finish += [steps] * sum(1 for n in running if n == 0)
        running = [n for n in running if n > 0]
    return steps, finish


def report(name, lengths, steps, finish):
    useful = sum(lengths)
    util = useful / (steps * SLOTS)
    mean = sum(finish) / len(finish)
    print(f"  {name}：{steps:>7,}步  利用率{util:6.1%}  "
          f"平均完成时间{mean:>8,.0f}步")


def run(title, lengths):
    print(f"{title}（{N}个请求，平均输出{sum(lengths) / N:.0f}个token，"
          f"最长{max(lengths)}）")
    report("静态", lengths, *static(lengths))
    report("连续", lengths, *continuous(lengths))


def main():
    rng = random.Random(SEED)
    run("一样长", [300] * N)
    # 长度差别很大：大多数很短，少数很长，用对数正态分布来模拟
    skewed = [min(4000, max(1, int(rng.lognormvariate(5.3, 1.0))))
              for _ in range(N)]
    run("长短不一", skewed)


if __name__ == "__main__":
    main()
