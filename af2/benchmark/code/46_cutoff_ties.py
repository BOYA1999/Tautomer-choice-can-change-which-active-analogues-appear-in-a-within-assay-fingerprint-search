"""Repeat every ECFP4 canonical/raw search and resolve cutoff ties in both index orders."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from rank_exact import population_count, words_and_counts

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


@njit
def similarity(index, counts, query, size):
    scores = np.empty(len(index), dtype=np.float64)
    for i in range(len(index)):
        common = np.int64(0)
        for j in range(index.shape[1]):
            common += np.int64(population_count(index[i, j] & query[j]))
        scores[i] = common / max(1, counts[i] + size - common)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=ROOT / "data/fp/ecfp4.npz")
    args = parser.parse_args()
    pairs = pd.read_csv(RESULTS / "paired_neighbours.csv").query("scheme == 'ecfp4'").sort_values("lib_pos")
    with np.load(args.matrix) as matrix:
        library, sizes = words_and_counts(matrix["lib_std"])
        alt, alt_sizes = words_and_counts(matrix["q_raw_tautomer"][pairs.lib_pos.to_numpy()])
    changes = []
    for i, row in enumerate(pairs.to_dict("records")):
        pos = row["lib_pos"]
        lists = []
        for side, q, size in (("canonical",library[pos],sizes[pos]), ("raw",alt[i],alt_sizes[i])):
            scores = similarity(library, sizes, q, size)
            target = scores[pos]
            scores[pos] = -1.0
            assert 1 + (scores > target).sum() == row[side + "_best"]
            assert 1 + (scores >= target).sum() == row[side + "_worst"]
            cutoff = np.partition(scores, -10)[-10]
            above = np.flatnonzero(scores > cutoff)
            equal = np.flatnonzero(scores == cutoff)
            take = 10 - len(above)
            assert int(len(equal) > take) == row[side + "_cutoff_tied"]
            archived = set(map(int, row[side + "_top10"].split("|")))
            assert set(above) <= archived <= set(np.r_[above, equal]) and len(archived) == 10
            lists.append((set(np.r_[above,equal[:take]]), set(np.r_[above,equal[-take:]])))
        changes.append([10-len(x & y) for x,y in zip(*lists)])
    data = np.asarray(changes)
    both = (pairs.canonical_worst == 1) & (pairs.raw_worst == 1)
    clear = (pairs.canonical_cutoff_tied == 0) & (pairs.raw_cutoff_tied == 0)
    rows = []
    for label, mask in (("all", np.ones(len(pairs),dtype=bool)), ("unique", both), ("clear", both & clear)):
        rows.append(dict(group=label, n=int(mask.sum()), archived=pairs.loc[mask,"replaced"].mean(),
                         ascending=data[mask,0].mean(), descending=data[mask,1].mean()))
    pd.DataFrame(rows).to_csv(RESULTS / "cutoff_order_sensitivity.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
