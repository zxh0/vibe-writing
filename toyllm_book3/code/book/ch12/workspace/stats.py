def median(xs):
    s = sorted(xs)
    if not s:
        return None
    n = len(s)
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2


def mean(xs):
    if not xs:
        return None
    return sum(xs) / len(xs)
