"""Exact rank limits for a nominated record in a binary Tanimoto search."""
import numpy as np
from numba import njit, prange, types
from numba.extending import intrinsic


@intrinsic
def population_count(context, value):
    signature = types.uint64(types.uint64)

    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return signature, codegen


def words_and_counts(packed):
    bits = np.ascontiguousarray(packed, dtype=np.uint8)
    padding = (-bits.shape[1]) % 8
    if padding:
        bits = np.pad(bits, ((0, 0), (0, padding)))
    counts = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)[bits].sum(1, dtype=np.int64)
    return bits.view(np.uint64), counts


@njit(parallel=True, cache=True)
def rank_bounds(index, counts, query, query_counts, target):
    best = np.ones(len(query), dtype=np.int64)
    worst = np.ones(len(query), dtype=np.int64)
    for i in prange(len(query)):
        own = target[i]
        numerator = 0
        for j in range(index.shape[1]):
            numerator += np.int64(population_count(query[i, j] & index[own, j]))
        denominator = max(1, query_counts[i] + counts[own] - numerator)
        ahead = 0
        tied = 0
        for other in range(len(index)):
            if other == own:
                continue
            common = 0
            for j in range(index.shape[1]):
                common += np.int64(population_count(query[i, j] & index[other, j]))
            union = max(1, query_counts[i] + counts[other] - common)
            diff = common * denominator - numerator * union
            ahead += diff > 0
            tied += diff == 0
        best[i] += ahead
        worst[i] += ahead + tied
    return best, worst
