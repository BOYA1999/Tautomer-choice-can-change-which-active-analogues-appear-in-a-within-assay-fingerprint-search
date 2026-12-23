"""Read-only regression check of all six top-ten selections against the R14 input archives.

Install the package, then run:
    python validation/validate_r13.py DATA --output my_summary.json

DATA holds the unmodified Additional_file_2.zip, Additional_file_6.zip and
Additional_file_8.zip archives. No network, external executables or project
imports are used. This verifies ranking and retrieval from archived prepared
structures. It does not rerun structure preparation from the source SMILES.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import platform
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from decimal import Decimal
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from zipfile import ZipFile

import tautomer_review
from rdkit import rdBase
from tautomer_review import ReviewIndex


# External panel sources. Derive counts from the inputs.
SERIES = (
    ("initial", 2, "results/structures.csv"),
    ("additional", 2, "results/repeat/structures.csv"),
    ("patent", 2, "external/evidence/patent_structures.csv.gz"),
    ("heldout", 6, "R10_work/output/patent_structures.csv.gz"),
    ("extension", 6, "R11_work/extension/output/patent_structures.csv.gz"),
)
METHODS = {
    "P": (("base", "parent"), ("hybrid", "fixed_p"), ("adaptive", "adaptive_p")),
    "C": (("base", "canonical"), ("hybrid", "fixed_c"), ("adaptive", "adaptive_c")),
}
REF_FLAGS = ("fp_changed", "unique_first", "available", "switch")
ARCHIVES = (2, 6, 8)


def check(got, expected, location):
    if got != expected:
        raise ValueError(f"{location}: expected {expected!r}, got {got!r}")


def rows(z, member):
    with ExitStack() as stack:
        data = stack.enter_context(z.open(member))
        if member.endswith(".gz"):
            data = stack.enter_context(gzip.GzipFile(fileobj=data))
        text = stack.enter_context(io.TextIOWrapper(data, encoding="utf-8-sig", newline=""))
        yield from csv.DictReader(text)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def structure_panels(archive, member, series):
    by_panel = defaultdict(list)
    for row in rows(archive, member):
        if row.get("reason", "kept") != "kept" or row.get("cohort", series) != series:
            continue
        by_panel[row["assay"]].append({
            "id": row["compound"],
            "parent": row["parent"],
            "canonical": row["canonical"],
            "achiral": row["achiral"],
            "source_block": row["source_block"],
            "nm": row["nM"],
        })
    return dict(by_panel)


def check_lists(where, result, entry, side, nm, cid, *, reversed_order=False):
    """Match order, observed positives and the binary outcome for each strategy."""
    for reference, name in METHODS[side]:
        ids = result[name]
        check(ids, entry[reference + "_ids"].split("|"), where + " " + name)
        check(len(set(ids)), 10, where + " distinct IDs")
        positives = [x for x in ids if nm[x] * 10 <= nm[cid]]
        if not reversed_order:
            check("|".join(positives), entry[reference + "_hits"], where + " qualifying IDs")
        expected = bool(int(entry[reference]))
        check(bool(positives), expected, where + " recorded threshold")
        outcome = result["outcomes"][name]
        check(outcome["hit"], expected, where + " " + name + " hit")
        check(outcome["hit_ids"], positives, where + " " + name + " hit IDs")
        check(outcome["best_nm"], float(min(nm[x] for x in ids)), where + " best value")
        check(outcome["active_count"], sum(nm[x] <= 1000 for x in ids), where + " actives")


def verify_panel(series, assay, compounds, policy, features, reverse):
    """Evaluate every active registration with a separate index per assay."""
    loc = f"{series}/{assay}"
    nm = {x["id"]: Decimal(x["nm"]) for x in compounds}
    check(len(nm), len(compounds), loc + " unique registrations")
    active = {cid for cid, value in nm.items() if value <= 1000}
    pairs = defaultdict(dict)
    for row in policy:
        cid, side = row["query"], row["side"]
        if side in pairs[cid]:
            raise ValueError(f"{loc}/{cid} repeated direction {side}")
        pairs[cid][side] = row
    check(set(pairs), active, loc + " active query IDs")
    index = ReviewIndex.from_prepared(compounds)
    counts = Counter(panels=1, registrations=len(nm), active_queries=len(active),
                     informative_queries=0, informative_switches=0)
    for cid, directions in pairs.items():
        prefix = f"{loc}/{cid}"
        check(set(directions), {"P", "C"}, prefix + " directions")
        result = index.review(cid)
        feature = features.pop((series, assay, cid))
        expected_change = bool(int(feature[0]))
        for name, value in zip(("gap_p", "gap_c", "query_similarity"), feature[1:4]):
            if not math.isclose(result[name], float(value), rel_tol=1e-11, abs_tol=1e-12):
                raise ValueError(f"{prefix} {name} disagrees with the archived value")
        for name, value in zip(("near_p", "near_c", "eligible_count"), feature[4:]):
            check(result[name], int(value), prefix + " " + name)
        active_p = active.intersection(result["parent"])
        active_c = active.intersection(result["canonical"])
        check(active_p != active_c, expected_change, prefix + " active identities")
        check(result["active_change"], expected_change, prefix + " active_change")
        informative = result["fp_changed"] and result["unique_first"] and result["available"]
        counts["informative_queries"] += int(informative)
        counts["informative_switches"] += int(informative and result["switch"])
        counts["active_set_changes"] += int(result["active_change"])
        counts["switches_all_queries"] += int(result["switch"])
        for side, entry in directions.items():
            where = prefix + "/" + side
            check(int(informative), int(entry["eligible"]), where + " eligible")
            for flag in REF_FLAGS:
                check(result[flag], bool(int(entry[flag])), where + " " + flag)
            check(result["turnover"], int(entry["turnover"]), where + " turnover")
            check_lists(where, result, entry, side, nm, cid)
            counts["ordered_lists"] += 3
            if informative:
                for reference, _ in METHODS[side]:
                    counts["informative_" + reference + "_successes"] += int(entry[reference])
        if informative:
            opposite = index.review(cid, reverse_ties=True)
            for side in METHODS:
                entry = reverse.pop((series, assay, cid, side))
                where = prefix + "/reverse/" + side
                check_lists(where, opposite, entry, side, nm, cid, reversed_order=True)
                counts["reverse_ordered_lists"] += 3
    return counts


def verify(data):
    paths = {n: data / f"Additional_file_{n}.zip" for n in ARCHIVES}
    report = {
        "scope": "Ranking and selection from archived prepared structures, k=10.",
        "package_version": getattr(tautomer_review, "__version__", "unknown"),
        "rdkit_version": rdBase.rdkitVersion,
        "python_version": platform.python_version(),
        "sha256": {path.name: file_digest(path) for path in paths.values()},
        "series": {},
    }
    totals = Counter()
    with ExitStack() as stack:
        sources = {n: stack.enter_context(ZipFile(path)) for n, path in paths.items()}
        reverse = {}
        for row in rows(sources[8], "policy/reverse_lists.csv.gz"):
            key = row["series"], row["assay"], row["query"], row["side"]
            if key in reverse:
                raise ValueError(f"Duplicate reversed order row {key}")
            reverse[key] = row
        reverse_rows = len(reverse)
        features = {}
        for row in rows(sources[8], "edge/features.csv.gz"):
            key = row["series"], row["assay"], row["query"]
            if key in features:
                raise ValueError(f"Duplicate query feature row {key}")
            features[key] = tuple(row[x] for x in ("active_change", "gap_p", "gap_c",
                                                   "query_fp_similarity", "near_p", "near_c", "index_size"))
        feature_rows = len(features)
        all_rows = rows(sources[8], "policy/lists.csv.gz")
        groups = groupby(all_rows, key=itemgetter("series"))
        for series, archive, member in SERIES:
            name, subset = next(groups, (None, ()))
            check(name, series, "series in archived list table")
            structures = structure_panels(sources[archive], member, series)
            if not structures:
                raise ValueError("Missing panels for " + series)
            expected_panels = len(structures)
            count = Counter()
            for assay, entries in groupby(subset, key=itemgetter("assay")):
                compounds = structures.pop(assay)
                count.update(verify_panel(series, assay, compounds, entries, features, reverse))
            check(len(structures), 0, series + " untested panels")
            check(count["panels"], expected_panels, series + " panels")
            check(count["ordered_lists"], 6 * count["active_queries"], series + " lists")
            report["series"][series] = dict(count)
            totals.update(count)
            print(f"{series}: {count['panels']} panels, {count['active_queries']} queries passed",
                  file=sys.stderr, flush=True)
        check(next(groups, None), None, "unexpected extra series")
        check(len(features), 0, "unmatched query rows")
        check(len(reverse), 0, "unmatched reverse query rows")
        check(totals["active_queries"], feature_rows, "feature coverage")
        check(totals["reverse_ordered_lists"], 3 * reverse_rows, "reversed ordered lists")
    report["total"] = dict(totals)
    report["status"] = "passed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="directory containing the three R14 input archives")
    parser.add_argument("--output", type=Path, help="new JSON output file (default print to stdout)")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error(f"{args.output} already exists. Specify a new JSON path.")
    report = verify(args.data)
    contents = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(contents)
    else:
        print(contents, end="")


if __name__ == "__main__":
    main()
