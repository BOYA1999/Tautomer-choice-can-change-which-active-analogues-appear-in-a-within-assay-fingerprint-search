"""Recreate the PDGFRβ worked example from source SMILES and assay values.

Make tautomer_review importable. Run python replay_case.py DATA --out NEW_FOLDER
DATA contains Additional_file_2.zip. Use --compare to also check Additional_file_8.zip.
"""
from __future__ import annotations

import argparse
import csv
import io
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from tautomer_review import Compound, ReviewIndex, render_html

ASSAY = "CHEMBL832268"
QUERY = "CHEMBL184913"
SOURCE = (
    "Adapted from ChEMBL 37, PDGFRβ assay CHEMBL832268, IC50 in nM. "
    "The study curated the panel and calculated all rankings. "
    "Adapted data are licensed under CC BY-SA 3.0 "
    "(https://creativecommons.org/licenses/by-sa/3.0/)."
)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def panel(data):
    with ZipFile(data / "Additional_file_2.zip") as z:
        with io.TextIOWrapper(z.open("results/structures.csv"),
                              encoding="utf-8-sig", newline="") as stream:
            rows = [r for r in csv.DictReader(stream)
                    if r["assay"] == ASSAY and r["reason"] == "kept"]
    check(len(rows) == len({r["compound"] for r in rows}), "Panel IDs")
    check({r["endpoint"] for r in rows} == {"IC50"}, "Endpoint")
    check({r["target"] for r in rows} == {"CHEMBL1913"}, "Target")
    return [Compound(r["compound"], r["source_smiles"], r["nM"]) for r in rows]


def verify(result, data):
    with ZipFile(data / "Additional_file_8.zip") as z:
        with gzip.open(z.open("policy/lists.csv.gz"), "rt", encoding="utf-8-sig", newline="") as stream:
            ref = [row for row in csv.DictReader(stream)
                   if row["series"] == "initial" and row["assay"] == ASSAY and row["query"] == QUERY]
    check(len(ref) == 2 and {r["side"] for r in ref} == {"P", "C"}, "Reference directions")
    for row in ref:
        for attr, key in [("base", "parent" if row["side"] == "P" else "canonical"),
                          ("hybrid", "fixed_" + row["side"].lower()),
                          ("adaptive", "adaptive_" + row["side"].lower())]:
            check(result[key] == row[attr + "_ids"].split("|"), key)
            check(result["outcomes"][key]["hit"] == bool(int(row[attr])), key + " hit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    result = ReviewIndex(panel(args.data)).review(
        QUERY, k=10, replace=2, fold=10, active_nm=1000
    )
    if args.compare:
        verify(result, args.data)
    report = render_html(result)
    check(report.count("</footer>") == 1, "Unexpected HTML report template")
    report = report.replace("</footer>", "<br>" + SOURCE + "</footer>")
    output = dict(result, data_source=SOURCE)
    args.out.mkdir(parents=True)
    stem = args.out / "PDGFRb_184913"
    stem.with_suffix(".html").write_text(report, encoding="utf-8", newline="\n")
    stem.with_suffix(".json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
