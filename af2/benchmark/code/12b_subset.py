"""Sample the fixed index and check its original MOSES rows and SMILES."""
import argparse
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=DATA / "lib_moses.csv")
    parser.add_argument("--moses", type=Path, default=DATA / "moses_dataset_v1.csv")
    args = parser.parse_args()
    with args.library.open(encoding="utf-8", newline="") as handle:
        size = sum(1 for _ in csv.DictReader(handle))
    positions = sorted(random.Random(42).sample(range(size), min(100_000, size)))
    selected = set(positions)
    queries = set(random.Random(43).sample(range(len(positions)), min(2_000, len(positions))))
    membership = []
    with args.library.open(encoding="utf-8", newline="") as handle:
        for i, row in enumerate(csv.DictReader(handle)):
            if i in selected:
                assert int(row["idx"]) == i
                membership.append(dict(lib_pos=len(membership), dedup_idx=i,
                                       moses_row_0based=row.get("moses_row_0based"),
                                       is_query=int(len(membership) in queries), raw_smiles=row["raw_smiles"]))
    # Legacy intermediates lack raw row IDs. Recover each from its unique source SMILES.
    wanted = {row["raw_smiles"]: row for row in membership}
    fallback = {row["raw_smiles"] for row in membership if row["moses_row_0based"] is None}
    found = set()
    with args.moses.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for original, values in enumerate(reader):
            key = values[0]
            if key not in wanted:
                continue
            row = wanted[key]
            if key in fallback and key in found:
                raise ValueError(f"Ambiguous original row for {key}")
            if row["moses_row_0based"] is None:
                row["moses_row_0based"] = original
            if int(row["moses_row_0based"]) == original:
                found.add(key)
    assert len(found) == len(wanted) == len(membership)
    with (DATA / "subset_membership.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(membership[0]))
        writer.writeheader()
        writer.writerows(membership)
    meta = dict(library_size=len(membership), queries=len(queries), seed_lib=42, seed_q=43)
    (DATA / "subset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Verified source SMILES for all {len(found):,} selected rows.")


if __name__ == "__main__":
    main()
