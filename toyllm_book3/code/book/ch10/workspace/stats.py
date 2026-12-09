def median(xs):
    s = sorted(xs)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return s[n // 2]


def mean(xs):
    return sum(xs) / len(xs)
