"""Verify rankings and outcomes against the prior analysis archives.

Supply the two corresponding original zip archives and a previously reproduced R9 embedding cache.
This script does not need to run the new patent extraction.
"""
from pathlib import Path
from zipfile import ZipFile
from types import SimpleNamespace
import argparse
import io
import json
import numpy as np
import pandas as pd

from evaluate import PRIMARY, SUPPORT, prepare, run, save


def frame(z, name):
    return pd.read_csv(io.BytesIO(z.read(name)), compression="gzip")


def match(left, right):
    assert left.index.equals(right.index), "Index mismatch"
    for k in left:
        if left[k].dtype.kind in "biuf":
            np.testing.assert_allclose(left[k], right[k], rtol=1e-10, atol=1e-13, err_msg=k)
        else:
            np.testing.assert_array_equal(left[k], right[k], err_msg=k)


def build(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    structures = out / "patent_structures.csv.gz"
    with ZipFile(a.archives / "Additional_file_2.zip") as z:
        structures.write_bytes(z.read("external/evidence/patent_structures.csv.gz"))
    args = SimpleNamespace(input=structures, out=out, embeddings=out, jobs=a.jobs)
    prepare(args)
    strings = pd.read_csv(out / "strings.csv").smiles
    all_strings = pd.read_csv(a.cache / "strings.csv").smiles
    ix = pd.Index(all_strings).get_indexer(strings)
    assert (ix >= 0).all()
    save(pd.read_csv(a.cache / "token_quality.csv").iloc[ix], out / "token_quality.csv")
    for method in PRIMARY[3:] + SUPPORT:
        np.save(out / (method + ".npy"), np.load(a.cache / (method + ".npy"), mmap_mode="r")[ix])
    run(args)


def verify(a):
    out = a.out
    counts = {}
    q = pd.read_csv(out / "queries.csv.gz")
    q["query"] = q.compound
    keys = ["assay", "query"]
    with ZipFile(a.archives / "Additional_file_2.zip") as z:
        old = frame(z, "external/evidence/patent_rankings.csv.gz").set_index(keys)
    now = q.set_index(keys)
    aliases = dict(unique_first="u", fp_changed="diff", clear10="clear", active_P="activeP", active_C="activeC",
                   better_P="hitP", better_C="hitC", active_change="changed", active_number="count",
                   switch="switch", best_P="Pvalue", best_C="Cvalue", extra="repl", U="union",
                   extend_C="extendC", extend_P="extendP", unique_pc="uP", unique_cc="uC")
    ren = {k: "ECFP4_" + v for k, v in aliases.items()}
    ren.update(available="available", query_nM="nM")
    match(old[list(ren)].rename(columns=ren), now)
    counts["fingerprint_queries"] = len(old)
    counts["fingerprint_fields"] = len(ren)
    ranks = pd.read_csv(out / "rankings.csv.gz", usecols=keys + ["method", "P_ids", "C_ids"])
    ecfp = ranks[ranks.method.eq("ECFP4")].set_index(keys)
    for side in "PC":
        k = side + "_ids"
        np.testing.assert_array_equal(old[k].str.split("|").map(lambda s: "|".join(s[:10])), ecfp[k])
    counts["ordered_ECFP4_lists"] = len(old) * 2
    now = q[q.omit.eq(0)].set_index(["assay", "compound"])
    with ZipFile(a.archives / "Additional_file_4.zip") as z:
        full = frame(z, "run/queries.csv.gz")
        pat = full.series.eq("patent")
        prior = full.loc[pat].set_index(["assay", "compound"])
        match(prior, now)
        counts["model_queries"] = len(prior)
        counts["model_fields"] = len(prior.columns)
        counts["ordered_model_lists"] = {}
        with np.load(io.BytesIO(z.read("run/top10.npz")), allow_pickle=False) as r9, \
                np.load(out / "top20.npz", allow_pickle=False) as rebuilt:
            for m in PRIMARY + SUPPORT:
                new = rebuilt[m][:, :, :10]
                if len(new) == len(q):
                    new = new[q.omit.eq(0)]
                np.testing.assert_array_equal(r9[m][pat], new, err_msg=m)
                counts["ordered_model_lists"][m] = len(new) * 2
        lists = pd.read_csv(out / "lists.csv.gz")
        eligible = q.loc[q.omit.eq(0), keys]
        lists = lists.merge(eligible, on=keys, how="inner", validate="many_to_one")
        idx = keys + ["method", "side", "k"]
        hybrid = frame(z, "decision/run/lists.csv.gz")
        hybrid = hybrid[hybrid.series.eq("patent")].set_index(idx).sort_index()
        match(hybrid[["base", "hit", "gain", "loss", "selected"]], lists.set_index(idx).sort_index())
        counts["hybrid_lists"] = len(hybrid)
        idx = keys + ["method", "side"]
        full = frame(z, "decision/run/replacement.csv.gz").rename(columns={"model": "method"})
        full = full[full.series.eq("patent")].set_index(idx).sort_index()
        full = full[["gain", "loss"]].rename(columns={"gain": "replacement_gain", "loss": "replacement_loss"})
        match(full, lists[lists.k.eq(10)].set_index(idx).sort_index())
        counts["full_replacements"] = len(full)
    counts["verified"] = True
    print(counts)
    (out / "crosscheck.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        if args.cache is None:
            parser.error("Need --cache to rebuild rankings from R9 vectors.")
        build(args)
    verify(args)
