"""Restore every eligible ChEMBL ID in each matched connectivity group and update target ranks."""
import argparse
import csv
import gzip
from pathlib import Path

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from lib_core import standardize_smiles

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chembl", type=Path, default=ROOT / "data/chembl_37_chemreps.txt.gz")
    parser.add_argument("--verify-full", action="store_true", help="Independently rerank each query against every entry in the completed index.")
    args = parser.parse_args()
    pairs = pd.read_csv(RES / "cross_pairs.csv")
    bg = pd.read_csv(RES / "cross_background.csv")
    present = set(pairs.chembl_id) | set(bg.loc[bg.standardizable.eq(1), "chembl_id"])
    wanted = {cid: row.block for row in pairs.itertuples() for cid in row.candidate_ids.split("|") if cid not in present}
    added = {}
    with gzip.open(args.chembl, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            cid = row["chembl_id"]
            if cid not in wanted:
                continue
            key, raw = row["standard_inchi_key"], row["canonical_smiles"]
            assert key[:14] == wanted[cid]
            std = standardize_smiles(raw)
            if std is None:
                raise ValueError(f"Could not standardise matching candidate {cid}")
            added[cid] = dict(chembl_id=cid, block=key[:14], source_smiles=raw,
                              standardized_smiles=std, standard_inchi_key=key)
            if len(added) == len(wanted):
                break
    assert added.keys() == wanted.keys()
    extra = pd.DataFrame([added[cid] for cid in sorted(added)])
    extra.to_csv(RES / "cross_additional_candidates.csv", index=False)
    smiles = set(extra.standardized_smiles) | set(pairs.z_raw) | set(pairs.z_std) | set(pairs.c_std)
    kept = bg[(bg.standardizable == 1) & (bg.shares_partner_id == 0)]
    if args.verify_full:
        import numba
        import numpy as np
        from rank_exact import rank_bounds, words_and_counts
        numba.set_num_threads(min(8, numba.get_num_threads()))
        smiles.update(kept.std_smiles)
    mols = {s: Chem.MolFromSmiles(s) for s in smiles}
    generators = {"ecfp4": rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint,
                  "maccs": rdMolDescriptors.GetMACCSKeysFingerprint,
                  "rdkit": rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048).GetFingerprint}
    ranks = pairs[["lib_pos", "block", "chembl_id", "n_candidates"]].copy()
    summaries = []
    multiple = pairs.n_candidates.gt(1)
    for scheme, generate in generators.items():
        fps = {s: generate(m) for s, m in mols.items()}
        others = [fps[s] for s in extra.standardized_smiles]
        if args.verify_full:
            def words(structures):
                bitrows = [np.frombuffer(DataStructs.BitVectToBinaryText(fps[s]), dtype=np.uint8) for s in structures]
                return words_and_counts(np.stack(bitrows))
            library, sizes = words([*pairs.c_std, *kept.std_smiles, *extra.standardized_smiles])
        for kind, inputs in (("raw", pairs.z_raw), ("standardized", pairs.z_std)):
            prefix = f"{scheme}_{kind}"
            old = "no_duplicate_ids_" + prefix
            best = pairs[old + "_best"].copy()
            worst = pairs[old + "_worst"].copy()
            # Increment the exact archived rank once per added ID above or tied with the nominated ID.
            for i, (q, t) in enumerate(zip(inputs, pairs.c_std, strict=True)):
                target = DataStructs.TanimotoSimilarity(fps[q], fps[t])
                scores = DataStructs.BulkTanimotoSimilarity(fps[q], others)
                best.iat[i] += sum(s > target for s in scores)
                worst.iat[i] += sum(s >= target for s in scores)
            if args.verify_full:
                queries, query_sizes = words(inputs)
                direct_best, direct_worst = rank_bounds(library, sizes, queries, query_sizes, np.arange(len(pairs)))
                np.testing.assert_array_equal(best, direct_best)
                np.testing.assert_array_equal(worst, direct_worst)
            ranks[prefix + "_best"] = best
            ranks[prefix + "_worst"] = worst
            summaries.append(dict(fingerprint=scheme, query_form=kind, n=len(pairs),
                                  index_size=len(pairs) + int(((bg.standardizable == 1) & (bg.shares_partner_id == 0)).sum()) + len(extra),
                                  filtered_inclusive=int(pairs[old + "_best"].eq(1).sum()),
                                  filtered_unique=int(pairs[old + "_worst"].eq(1).sum()),
                                  complete_inclusive=int(best.eq(1).sum()), complete_unique=int(worst.eq(1).sum()),
                                  n_multi=int(multiple.sum()), multi_filtered_unique=int(pairs.loc[multiple,old+"_worst"].eq(1).sum()),
                                  multi_complete_inclusive=int(best[multiple].eq(1).sum()), multi_complete_unique=int(worst[multiple].eq(1).sum())))
    ranks.to_csv(RES / "cross_complete_ranks.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(RES / "cross_candidate_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
