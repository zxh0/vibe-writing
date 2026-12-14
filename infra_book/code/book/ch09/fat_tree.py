"""第九章：胖树网络能连多少张卡，要多少台交换机。

只做算术。交换机有k个端口：
  两层胖树（FT2）：k台叶交换机，每台一半端口接卡、一半往上接k/2台脊交换机。
    能接 k*k/2 张卡，交换机 3k/2 台，交换机之间的链路 k*k/2 条；
    最远的两张卡之间经过3台交换机。
  三层胖树（FT3）：能接 k*k*k/4 张卡，交换机 5k*k/4 台，
    交换机之间的链路 k*k*k/2 条；最远经过5台交换机。
  多平面两层胖树（MPFT）：每个节点8张卡、8块网卡，第i块网卡接第i个平面，
    每个平面是一个独立的两层胖树，所以规模是两层胖树的8倍。

“每张卡摊到”的交换机和链路，大致决定了每张卡摊到的网络成本。

用法：python3 fat_tree.py
"""

PLANES = 8


def ft2(k):
    return k * k // 2, 3 * k // 2, k * k // 2, 3


def ft3(k):
    return k ** 3 // 4, 5 * k * k // 4, k ** 3 // 2, 5


def mpft(k):
    cards, switches, links, hops = ft2(k)
    return cards * PLANES, switches * PLANES, links * PLANES, hops


def width(text):
    return sum(2 if ord(c) > 127 else 1 for c in text)


def left(text, n):
    return text + " " * (n - width(text))


def main():
    for k, kind in [(64, "InfiniBand"), (128, "以太网")]:
        print(f"交换机{k}口（{kind}）")
        print(left("  拓扑", 18) + "能接的卡    交换机       链路"
              "  每卡交换机  每卡链路  最多经过")
        for name, fn in [("两层胖树", ft2), (f"{PLANES}平面两层胖树", mpft),
                         ("三层胖树", ft3)]:
            cards, switches, links, hops = fn(k)
            print(left("  " + name, 16) + f"{cards:10,}{switches:10,}"
                  f"{links:11,}{switches / cards:12.3f}{links / cards:10.1f}"
                  f"{hops:9d}台")
        print()


if __name__ == "__main__":
    main()
