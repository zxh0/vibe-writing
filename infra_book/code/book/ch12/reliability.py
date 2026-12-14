"""第十二章：可靠性的几笔账。

只做算术，只用标准库，分三部分。

一、几个9：可用性换成一个月、一年里允许停多久。
二、串联：一个请求要依次经过n个组件，每个都是99.99%，
    整体还剩多少；外加一个大家共用的依赖（比如DNS）时又如何。
三、为什么评测抓不到“变笨”：一部分请求（比例p）出了问题，
    其中只有一部分（比例q）会让评测题答错，
    要多少道题才能把这点下降和评测本身的噪声区分开；
    以及一个用户发了k个请求，至少碰上一次的概率。
    q和基线通过率都是假设，用来说明量级。

用法：python3 reliability.py
"""
import math

MIN_MONTH = 30 * 24 * 60
MIN_YEAR = 365 * 24 * 60


def nines():
    print("一  可用性和允许的停机时间")
    print("  可用性    每30天（分钟）   每年（小时）")
    for a in (0.995, 0.999, 0.9996, 0.9997, 0.9999, 0.99999):
        down = 1 - a
        print(f"  {a * 100:7.3f}%{down * MIN_MONTH:15.1f}"
              f"{down * MIN_YEAR / 60:15.2f}")


def series():
    print("\n二  串联：每个组件99.99%，一个请求依次经过n个")
    print("   n    整体可用性   每30天停机（分钟）")
    for n in (1, 5, 10, 20, 50):
        a = 0.9999 ** n
        print(f"  {n:2d}    {a * 100:8.3f}%{(1 - a) * MIN_MONTH:16.1f}")


Z = 2.8          # 两次评测之差超过约2.8个标准差，才算看出了下降
BASE = 0.8       # 评测基线通过率（假设）


def questions_needed(drop):
    """两次各做n道题，通过率之差的标准差是sqrt(2*BASE*(1-BASE)/n)，
    要让drop大于Z倍标准差，需要的n。"""
    return math.ceil(Z * Z * 2 * BASE * (1 - BASE) / (drop * drop))


def detection():
    print("\n三  评测要做多少道题，才能看出通过率的下降")
    print(f"  （基线通过率{BASE:.0%}；出问题的请求里，只有比例q会让题答错）")
    qs = (1.0, 0.5, 0.2)
    print("  出问题的比例p" + "".join(f"{'q=' + str(q):>11}" for q in qs))
    for p in (0.008, 0.05, 0.16):
        cells = "".join(f"{questions_needed(p * q):11,}" for q in qs)
        print(f"  {p:>10.1%}   {cells}")

    print("\n  一个用户发了k个请求，至少碰上一次的概率")
    ks = (1, 10, 50, 200)
    print("  出问题的比例p" + "".join(f"{'k=' + str(k):>9}" for k in ks))
    for p in (0.008, 0.05, 0.16):
        cells = "".join(f"{1 - (1 - p) ** k:9.0%}" for k in ks)
        print(f"  {p:>10.1%}   {cells}")


def main():
    nines()
    series()
    detection()


if __name__ == "__main__":
    main()
