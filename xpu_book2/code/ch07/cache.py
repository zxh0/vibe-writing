# /// script
# requires-python = ">=3.10"
# ///
"""同样大小的片上存储，用LRU缓存，还是由软件决定放什么？"""
from collections import OrderedDict


def lru(trace, size):
    """返回命中率：装不下时，扔掉最久没有用过的那一块。"""
    cache, hits = OrderedDict(), 0
    for block in trace:
        if block in cache:
            hits += 1
            cache.move_to_end(block)
        else:
            cache[block] = True
            if len(cache) > size:
                cache.popitem(last=False)
    return hits / len(trace)


def pinned(trace, size):
    """软件管理：固定留住前size-1块，剩下的一块位置用来周转。"""
    keep = set(range(size - 1)) if max(trace) >= size else set(range(size))
    seen, hits = set(), 0
    for block in trace:
        hits += block in keep and block in seen
        seen.add(block)
    return hits / len(trace)


if __name__ == "__main__":
    size, rounds = 24, 100
    print(f"存储能放{size}块，从头到尾循环访问{rounds}遍")
    print("数据共几块   LRU命中率   软件管理命中率")
    for n in (16, 24, 25, 32, 48):
        trace = list(range(n)) * rounds
        print(f"{n:>8}{lru(trace, size):>13.1%}{pinned(trace, size):>15.1%}")
