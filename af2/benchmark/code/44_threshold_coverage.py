"""Tanimoto threshold coverage of the fixed ten-neighbour benchmark."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--matrix", type=Path, default=root/"data/fp/ecfp4.npz")
    args = parser.parse_args()
    matrix = args.matrix
    paired = root/"results/paired_neighbours.csv"
    matrix_sha = digest(matrix)
    rows = pd.read_csv(paired).query("scheme == 'ecfp4'").sort_values("lib_pos")
    ids = rows.lib_pos.to_numpy()
    with np.load(matrix) as f:
        np.testing.assert_array_equal(ids, np.flatnonzero(f["is_query"] & f["mask_q_raw_tautomer"]))
        assert f["mask_lib_raw"][ids].all() and f["mask_lib_std"][ids].all()
        index = f["lib_std"]
        as_distributed = f["lib_raw"][ids]
        alternative = f["q_raw_tautomer"][ids]
    canonical = index[ids]
    bit_counts = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)

    def numerator_denominator(first, second):
        intersection = bit_counts[first & second].sum(axis=-1, dtype=np.int32)
        union = bit_counts[first | second].sum(axis=-1, dtype=np.int32)
        assert (union > 0).all()
        return intersection, union

    def score_list(column, query):
        neighbours = np.array([v.split("|") for v in rows[column]], dtype=np.int32)
        assert neighbours.shape == (len(rows), 10) and (neighbours != ids[:, None]).all()
        num, den = numerator_denominator(query[:, None, :], index[neighbours])
        assert (num[:, :-1] * den[:, 1:] >= num[:, 1:] * den[:, :-1]).all()
        return num, den

    base_num, base_den = score_list("canonical_top10", canonical)
    alt_num, alt_den = score_list("raw_top10", alternative)
    target_num, target_den = numerator_denominator(canonical, alternative)
    unique = ((rows.canonical_worst == 1) & (rows.raw_worst == 1)).to_numpy()
    source_equal = (canonical == as_distributed).all(axis=1)
    n = len(ids)
    result = {
        "matrix_sha256": matrix_sha,
        "paired_lists_sha256": digest(paired),
        "all_eligible_queries": n,
        "both_drawings_uniquely_first": int(unique.sum()),
        "median_10th_other_tanimoto_in_unique_first_subgroup": {
            "canonical": float(np.median((base_num / base_den)[unique, -1])),
            "alternative": float(np.median((alt_num / alt_den)[unique, -1])),
        },
        "thresholds_in_unique_first_subgroup": [],
        "as_distributed_MOSES_controls_all_eligible": {
            "fingerprint_equal_source_to_canonical": int(source_equal.sum()),
            "fingerprint_equal_generated_alternative_to_canonical": int((canonical == alternative).all(axis=1).sum()),
            "fingerprint_equal_source_to_generated_alternative": int((as_distributed == alternative).all(axis=1).sum()),
            "upper_bound_mean_replacements_source_to_canonical_fixed_index_and_tie_rule":
                10.0 * int((~source_equal).sum()) / n,
        },
    }
    for pct in [50, 60, 70, 80]:
        c = (100 * base_num[unique] >= pct * base_den[unique]).sum(axis=1)
        a = (100 * alt_num[unique] >= pct * alt_den[unique]).sum(axis=1)
        result["thresholds_in_unique_first_subgroup"].append({
            "inclusive_percent_cutoff": pct,
            "canonical_zero_other": int((c == 0).sum()),
            "alternative_zero_other": int((a == 0).sum()),
            "both_zero_other": int(((c == 0) & (a == 0)).sum()),
            "both_have_all_ten_other": int(((c == 10) & (a == 10)).sum()),
            "canonical_has_all_ten_other": int((c == 10).sum()),
            "alternative_has_all_ten_other": int((a == 10).sum()),
            "alternative_target_meets_cutoff": int((100 * target_num[unique] >= pct * target_den[unique]).sum()),
        })
    result["notes"] = [
        "A threshold is applied to the ten highest-scoring other records already returned by either search. Zero is exact even for the unrestricted library.",
        "An identical fingerprint forces an identical ten-ID list on the same fixed index with the same tie rule. Each of the remaining pairs can replace at most ten IDs. The bound applies to the eligible source/canonical pairs.",
        "The threshold experiment is local to the 100,000-record MOSES/ZINC index. Eighty percent is a documented ChEMBL API example, not an assertion about a current default or a universally suitable cutoff.",
    ]
    payload = json.dumps(result, indent=2) + "\n"
    (root/"results/neighbour_thresholds.json").write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()

