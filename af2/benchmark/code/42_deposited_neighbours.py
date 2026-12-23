"""Compare raw ZINC and ChEMBL ECFP4 queries on the same two fixed ChEMBL indices."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)


@lru_cache(maxsize=None)
def fingerprint(smiles):
    return FP.GetFingerprint(Chem.MolFromSmiles(smiles))


def retrieve(scores, own, target_score):
    best = 1 + np.count_nonzero(scores > target_score)
    worst = 1 + np.count_nonzero(scores >= target_score)
    cutoff = np.partition(scores, -10)[-10]
    above = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)
    top = np.concatenate([above, tied[:10-len(above)]])
    order = np.lexsort((top, -scores[top]))
    assert own not in top
    return int(best), int(worst), top[order], int(len(above) + len(tied) > 10)


def describe(label, sample):
    return dict(group=label, n=len(sample), n_different_fingerprint=int((~sample.identical_fp).sum()),
                total_replaced=int(sample.replaced.sum()), mean_replaced=sample.replaced.mean(),
                n_replaced_at_least_one=int(sample.replaced.gt(0).sum()))


def main():
    RDLogger.DisableLog("rdApp.warning")
    pairs = pd.read_csv(RES / "cross_pairs.csv")
    bg = pd.read_csv(RES / "cross_background.csv")
    bg = bg[(bg.standardizable == 1) & (bg.shares_partner_id == 0)]
    extra = pd.read_csv(RES / "cross_additional_candidates.csv")
    complete = pd.read_csv(RES / "cross_complete_ranks.csv").set_index("lib_pos")
    index_ids = list(pairs.chembl_id) + list(bg.chembl_id) + list(extra.chembl_id)
    assert len(set(index_ids)) == len(index_ids)
    library = [fingerprint(x) for x in list(pairs.c_std) + list(bg.std_smiles) + list(extra.standardized_smiles)]
    sizes = {"id_filtered": len(library)-len(extra), "all_candidates": len(library)}
    records = []
    for i, row in enumerate(pairs.itertuples(index=False)):
        zfp, cfp = fingerprint(row.z_raw), fingerprint(row.c_raw)
        same = zfp == cfp
        z = np.asarray(DataStructs.BulkTanimotoSimilarity(zfp, library))
        c = z if same else np.asarray(DataStructs.BulkTanimotoSimilarity(cfp, library))
        z_target, c_target = z[i], c[i]
        z[i] = c[i] = -1.0
        for name, size in sizes.items():
            a = retrieve(z[:size], i, z_target)
            b = a if same else retrieve(c[:size], i, c_target)
            expected = ((row.no_duplicate_ids_ecfp4_raw_best, row.no_duplicate_ids_ecfp4_raw_worst) if name == "id_filtered"
                        else tuple(complete.loc[row.lib_pos, ["ecfp4_raw_best","ecfp4_raw_worst"]]))
            assert a[:2] == expected
            records.append(dict(index=name, lib_pos=row.lib_pos, chembl_id=row.chembl_id,
                                raw_identical=row.raw_identical, identical_fp=same, z_best=a[0], z_worst=a[1],
                                c_best=b[0], c_worst=b[1], z_cutoff_tied=a[3], c_cutoff_tied=b[3],
                                zinc_top10="|".join(index_ids[j] for j in a[2]),
                                chembl_top10="|".join(index_ids[j] for j in b[2]),
                                replaced=10-len(set(a[2]) & set(b[2]))))
    table = pd.DataFrame(records)
    table.to_csv(RES / "deposited_neighbours.csv", index=False)
    summaries = []
    for name, rows in table.groupby("index", sort=False):
        both = (rows.z_worst == 1) & (rows.c_worst == 1)
        clear = (rows.z_cutoff_tied == 0) & (rows.c_cutoff_tied == 0)
        different = ~rows.identical_fp
        for label, sample in (("all", rows), ("both_unique", rows[both]),
                              ("raw_structures_differ", rows[rows.raw_identical == 0]),
                              ("different_fp", rows[different]), ("both_unique_different_fp", rows[both & different]),
                              ("both_unique_different_fp_clear", rows[both & different & clear])):
            summaries.append(dict(index=name, index_size=sizes[name], **describe(label, sample)))
    summary = pd.DataFrame(summaries)
    summary.to_csv(RES / "deposited_neighbour_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
