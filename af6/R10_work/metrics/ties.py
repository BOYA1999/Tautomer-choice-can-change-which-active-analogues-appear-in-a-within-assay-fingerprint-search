"""Exact ECFP4 tenfold-hit bounds over every choice in the boundary tier.

Compute per-drawing bounds. No assumption about a joint distribution or independence
of the two rankings is needed to certify a switch under all possible tie orders.
"""
import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import save
from validate import fingerprint, tanimoto


def boundary(scores, qualifying, indices):
    # The panel is sorted by increasing numeric ID.
    order = indices[np.argsort(-scores[indices], kind="stable")]
    descending = indices[::-1][np.argsort(-scores[indices[::-1]], kind="stable")]
    kth = scores[order[9]]
    ahead = indices[scores[indices] > kth]
    tier = indices[scores[indices] == kth]
    n, m, slots = len(tier), int(qualifying[tier].sum()), 10 - len(ahead)
    assert 0 < slots <= n
    certain = bool(qualifying[ahead].any())
    lower = int(certain or n - m < slots)
    upper = int(certain or m > 0)
    ascending = int(qualifying[order[:10]].any())
    reverse = int(qualifying[descending[:10]].any())
    assert lower <= ascending <= upper and lower <= reverse <= upper
    p_hit = 1 if certain else 1 - comb(n-m, slots) / comb(n, slots)
    assert lower <= p_hit <= upper
    return dict(ahead_hits=int(qualifying[ahead].sum()), tier_size=n, tier_hits=m, slots=slots,
                clear10=int(n == slots), hit=ascending, reverse=reverse, minimum=lower,
                maximum=upper, uniform_hit=p_hit)


def check(base):
    data = pd.read_csv(base / "records.csv", float_precision="round_trip")
    q = pd.read_csv(base / "queries.csv.gz", float_precision="round_trip").set_index(["assay", "compound"])
    rows = []
    for aid, g in data.groupby("assay", sort=False):
        assert (np.diff(g.cid) > 0).all()
        mol = [fingerprint(s) for s in g.canonical]
        ids, key, ach = g.compound.to_numpy(), g.source_block.to_numpy(), g.achiral.to_numpy()
        nm = g.nM.to_numpy()
        for i in np.flatnonzero(g["query"] & g["diff"].eq(1)):
            row = q.loc[(aid, ids[i])]
            if not row.available:
                continue
            eligible = np.flatnonzero((key != key[i]) & (ach != ach[i]))
            qualifying = 10 * nm <= nm[i] + 1e-10
            details = dict(cohort=row.cohort, assay=aid, compound=ids[i], primary=int(row.primary),
                           fp_opportunity=int(row.fp_opportunity), same_key=int(row.same_key),
                           clear10=int(row.ECFP4_clear), switch=int(row.ECFP4_switch))
            for side, fp in [("P", fingerprint(g.parent.iloc[i])), ("C", mol[i])]:
                z = boundary(np.array([tanimoto(x, fp) for x in mol]), qualifying, eligible)
                assert z["hit"] == row["ECFP4_hit" + side] and z["clear10"] == row["ECFP4_clear" + side]
                details.update({side + "_" + key: value for key, value in z.items()})
            details["reverse_switch"] = int(details["P_reverse"] != details["C_reverse"])
            details["forced_switch"] = int(details["P_minimum"] > details["C_maximum"] or
                                           details["C_minimum"] > details["P_maximum"])
            details["forced_same"] = int(details["P_minimum"] == details["P_maximum"] ==
                                         details["C_minimum"] == details["C_maximum"])
            assert details["forced_switch"] <= min(details["switch"], details["reverse_switch"])
            assert not (details["forced_same"] and (details["switch"] or details["reverse_switch"]))
            rows.append(details)
    out = pd.DataFrame(rows)
    save(out, base / "boundary_ties.csv")
    if len(out):
        print(out.loc[out.primary.eq(1), ["switch", "forced_switch", "reverse_switch", "forced_same"]].sum())
        print(out.loc[out.primary.eq(1) & out.switch.eq(1),
                      ["compound", "clear10", "switch", "forced_switch", "reverse_switch", "P_uniform_hit", "C_uniform_hit"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    check(parser.parse_args().out)
