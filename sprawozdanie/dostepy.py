"""Adresy, do których sięgają wątki kerneli z src/gpu.cu (te same wzory co w kodzie).

Korzystają z tego rysunki i tabele w sprawozdaniu, więc nic nie jest rysowane "z głowy".
"""
from collections import defaultdict

WARP = 32
BANKS = 32
SEGMENT = 8  # słów float w jednej transakcji 32 B (jednostka dostępu dla CC 6.x)


def side(bs, r):
    return bs + 2 * r


def width(variant, bs, r, padded=True):
    """Odstęp między kolejnymi wierszami (wariant 1) lub kolumnami (wariant 2) kafelka."""
    s = side(bs, r)
    if variant == 2 or bs % BANKS == 0 or not padded:
        return s
    return s + (bs - s % BANKS + BANKS) % BANKS


def global_reads(variant, bs, r, warp):
    """Kolejne odczyty TAB jednego warpa: lista instrukcji, każda to {wątek: (y, x)} w kafelku."""
    s, warps = side(bs, r), bs * bs // WARP
    result = []
    for outer in range(warp, s, warps):
        for start in range(0, s, WARP):
            lanes = range(min(WARP, s - start))
            result.append({l: (outer, start + l) if variant == 1 else (start + l, outer)
                           for l in lanes})
    return result


def transactions(read, row0, col0, n):
    """Liczba transakcji 32 B potrzebnych na jedną instrukcję odczytu warpa."""
    return len({((row0 + y) * n + col0 + x) // SEGMENT for y, x in read.values()})


def shared_read(variant, bs, r, warp, u, v, padded=True):
    """Odczyt nr (u, v) z kafelka: {wątek warpa: numer słowa}."""
    w = width(variant, bs, r, padded)
    result = {}
    for lane in range(WARP):
        tid = warp * WARP + lane
        tx, ty = tid % bs, tid // bs
        result[lane] = (ty + u) * w + tx + v if variant == 1 else (tx + v) * w + ty + u
    return result


def passes(read):
    """Rozkład odczytu na przebiegi: w jednym przebiegu bank wydaje jedno słowo."""
    queues = defaultdict(list)
    for lane, word in read.items():
        queues[word % BANKS].append((lane, word))
    count = max(len(q) for q in queues.values())
    return [{bank: q[p] for bank, q in queues.items() if p < len(q)} for p in range(count)]
