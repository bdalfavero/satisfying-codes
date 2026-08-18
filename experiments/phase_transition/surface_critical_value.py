from math import comb

import numpy as np


def crit_value(
    n,
    r,
    M,
    k,
    w,
    c0=np.exp(1.189766),
    A=np.exp(-1.768717),
    a=1.007879,
    b=1.774860,
    c=1.851453,
    d=-0.337051,
    e=-0.436125,
):
    return c0 + A * n**a * r**b * (np.log(M)) ** c * k**d * w**e


def num_errors(n, d):
    total = 0
    for w in range(d):
        total += 3**w * comb(n, w)
    return total


if __name__ == "__main__":
    n = 9
    k = 1
    d = 3
    r = n - k
    w = d
    M = num_errors(n, d)
    m_c = crit_value(n, r, M, k, w)
    print(f"M = {M}")
    print(f"m_c = {m_c}")
