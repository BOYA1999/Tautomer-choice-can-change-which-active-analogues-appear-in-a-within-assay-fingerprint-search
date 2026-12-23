"""Verify every archived MOSES row number and source SMILES against the pinned original file."""
import argparse
import csv
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MOSES_SHA256 = "bb47a94d347afd476d3828b5e26dceeabc42a2d8cf92a791d00349f22fea0d8b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moses", type=Path, default=ROOT / "data/moses_dataset_v1.csv")
    opts = parser.parse_args()
    with opts.moses.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == MOSES_SHA256
    members = pd.read_csv(ROOT / "data/subset_membership.csv")
    pairs = pd.read_csv(ROOT / "results/cross_pairs.csv")
    lookup = dict(zip(members.moses_row_0based, members.raw_smiles, strict=True))
    assert len(lookup) == len(members) == 100_000
    with opts.moses.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for i, row in enumerate(reader):
            if i in lookup:
                assert row[0] == lookup.pop(i), f"Source mismatch at MOSES row {i}"
    assert not lookup, "Source does not contain every archived row"
    indexed = members.set_index("lib_pos").loc[pairs.lib_pos]
    for left, right in (("dedup_idx","dedup_idx"),("moses_row_0based","moses_row_0based"),("raw_smiles","z_raw")):
        assert (indexed[left].to_numpy() == pairs[right].to_numpy()).all()
    print(f"Verified {len(members):,} original MOSES records and {len(pairs):,} cross-database records.")


if __name__ == "__main__":
    main()
