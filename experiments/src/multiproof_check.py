"""Numerical check of Proposition 1 (multiproof size) on RFC 6962 trees and the multiproof sizes of Section VI-D."""
import math, random, itertools
def split(n): return 1 << ((n - 1).bit_length() - 1)
def mp(lo, hi, I):
    """digests in RFC 6962 multiproof for sorted index list I within leaves [lo,hi)"""
    if not I: return 1
    if hi - lo == 1: return 0
    k = lo + split(hi - lo)
    L = [i for i in I if i < k]; R = [i for i in I if i >= k]
    return mp(lo, k, L) + mp(k, hi, R)
def single(n, i): return mp(0, n, [i])
def bound(n, m): return m * math.ceil(math.log2(n / m)) + m if m < n else 0
worst = 0; viol = []
random.seed(1)
for n in list(range(1, 300)) + [500, 777, 1000, 2048, 3001, 4708, 5000]:
    for m in sorted(set([1, 2, 3, 5, 8, 16, 32, 64, 96, 128, n // 3, n // 2, n - 1, n]) - {0}):
        if m > n: continue
        trials = [sorted(random.sample(range(n), m)) for _ in range(40)]
        step = n / m; trials.append(sorted(set(int(i * step) for i in range(m))))  # evenly spread
        for I in trials:
            c = mp(0, n, I)
            if c > bound(n, m): viol.append((n, m, c, bound(n, m)))
            if m < n: worst = max(worst, c / max(1, m * math.log2(n / m)))
print("violations", len(viol), viol[:5]); print("max ratio vs m log2(n/m):", round(worst, 3))
# single-leaf proof length = ceil(log2 n)?
print(all(single(n, i) <= math.ceil(math.log2(n)) for n in range(2, 600) for i in range(0, n, 7)))
for n, m in [(470, 96), (700, 96), (4708, 96), (300, 16), (100, 16)]:
    I = sorted(random.sample(range(n), m)); c = mp(0, n, I); ind = sum(single(n, i) for i in I)
    print(n, m, "multi", c, "individual", ind, "ratio", round(c / ind, 3), "bytes", 32 * c, 32 * ind)

random.seed(7)
for n, m in [(500, 96), (200, 16)]:      # Q8: q*B records of an institution with n records
    a = [mp(0, n, sorted(random.sample(range(n), m))) for _ in range(2000)]
    print(f"n={n}, m={m}: multiproof {sum(a)/len(a):.0f} digests ({32*sum(a)/len(a)/1000:.1f} KB) on average, bound {bound(n, m)}")
