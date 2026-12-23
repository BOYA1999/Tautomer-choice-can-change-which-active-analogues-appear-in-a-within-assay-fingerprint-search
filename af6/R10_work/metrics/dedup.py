"""Sensitivity analysis after removing every member of a repeated within-assay achiral group.

The original panel selection remains fixed. Do not impute activities, replace assays or
reapply population screens. R9 requires >=11 eligible applicants even for the cutoff tie check.
Cached embeddings are unchanged, and both P and C inputs are those in the original records.
"""
import argparse
import json
from pathlib import Path
import shutil

from evaluate import pd, prepare, run, save, sha


def rerank(args):
    base, out = args.base, args.out
    if base.resolve() == out.resolve():
        raise ValueError("Use a separate output directory for sensitivity analysis.")
    meta = json.loads((base / "input.json").read_text(encoding="utf-8"))
    assert sha(base / "records.csv") == meta["records_sha256"]
    assert sha(base / "strings.csv") == meta["strings_sha256"]
    data = pd.read_csv(base / "records.csv", float_precision="round_trip", low_memory=False)
    out.mkdir(parents=True, exist_ok=True)
    data["duplicate"] = data.duplicated(["assay", "achiral"], keep=False)
    keep = data.loc[~data.duplicate].copy()
    assert not keep.duplicated(["assay", "achiral"]).any()
    # Achiral identity is now unique, so source-block exclusion includes self.
    count = keep.groupby("assay").cid.transform("size") - keep.groupby(["assay", "source_block"]).cid.transform("size")
    keep["unevaluable"] = keep["query"] & (count < 11)
    keep["ranked"] = keep["query"] & ~keep.unevaluable
    inventory = data.groupby(["cohort", "assay"]).agg(
        original_records=("cid", "size"), original_queries=("query", "sum"),
        removed_records=("duplicate", "sum"))
    left = keep.groupby(["cohort", "assay"]).agg(
        retained_records=("cid", "size"), retained_active=("query", "sum"),
        insufficient_candidates=("unevaluable", "sum"), ranked_queries=("ranked", "sum"))
    inventory = inventory.join(left, how="left").fillna(0).astype(int)
    inventory["removed_active"] = inventory.original_queries - inventory.retained_active
    inventory["evaluable"] = inventory.ranked_queries.gt(0).astype("int8")
    save(inventory.reset_index(), out / "attrition.csv")
    save(data.loc[data.duplicate, ["cohort", "assay", "compound", "achiral", "nM"]], out / "excluded.csv.gz")
    save(keep.loc[keep.unevaluable, ["cohort", "assay", "compound", "achiral", "nM"]], out / "insufficient.csv")
    keep["query"] = keep.ranked
    eligible = keep.loc[keep.groupby("assay").ranked.transform("any"), data.columns.drop("duplicate")].copy()
    save(eligible, out / "records.csv")
    shutil.copyfile(base / "strings.csv", out / "strings.csv")
    meta.update(
        parent_records_sha256=meta["records_sha256"], records_sha256=sha(out / "records.csv"),
        selection="Exclude all members of each repeated (assay, achiral) group before ranking",
        original_panels=len(inventory), original_records=len(data),
        original_queries=int(data["query"].sum()), removed_records=int(data.duplicate.sum()),
        removed_active=int(inventory.removed_active.sum()),
        insufficient_queries=int(keep.unevaluable.sum()), panels=eligible.assay.nunique(),
        records=len(eligible), queries=int(eligible["query"].sum()))
    (out / "input.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    rerank(parser.parse_args())
