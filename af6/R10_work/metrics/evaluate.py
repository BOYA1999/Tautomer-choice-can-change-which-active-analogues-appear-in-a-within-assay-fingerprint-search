"""Paired ranking and retrieval outcomes in independent BindingDB patent assays.

The structures, panel membership, and assay medians are fixed before ranking.
Use prepare first, generate encoder vectors in the order of strings.csv, then run.
"""
from __future__ import annotations
import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "2"

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
from scipy.stats import hypergeom

FINGERPRINTS = ["ECFP4", "ECFP6", "MACCS"]
PRIMARY = FINGERPRINTS + ["ChemBERTa", "MoLFormer"]
SUPPORT = ["ChemAtom", "ChemMean", "MolCore", "TokenCount"]
GENS = [rdFingerprintGenerator.GetMorganGenerator(radius=r, fpSize=2048,
                                                  includeChirality=False) for r in (2, 3)]


def save(frame, path):
    opts = dict(index=False, lineterminator="\n")
    if path.suffix == ".gz":
        opts["compression"] = dict(method="gzip", mtime=0, compresslevel=4)
    frame.to_csv(path, **opts)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def nonstereo(s):
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        raise ValueError(f"Could not parse {s}")
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True)


def workmap(fn, strings, jobs):
    if jobs <= 1 or len(strings) < 500:
        return list(map(fn, strings))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(fn, strings, chunksize=100))


def structure_inputs(data, jobs):
    required = ["assay", "compound", "source_block", "parent", "canonical", "achiral", "nM"]
    d = data.copy()
    if d.empty or d[required].isna().any().any() or (d[required] == "").any().any():
        raise ValueError("Expected nonempty complete records.")
    d["nM"] = pd.to_numeric(d.nM).astype("float64")
    if not np.isfinite(d.nM).all() or not (d.nM > 0).all():
        raise ValueError("Potencies must be positive finite nM values.")
    if "cohort" not in d:
        d["cohort"] = "patent"
    d["series"] = d["cohort"]
    d["compound"] = d.compound.astype(str)
    d["cid"] = d.compound.str.extract(r"(\d+)$")[0].astype("int64")
    if d.duplicated(["assay", "cid"]).any():
        raise ValueError("Registration IDs must be unique within each assay.")
    for k in ["cohort", "endpoint", "patent", "uniprot", "eaid"]:
        if k in d and not d.groupby("assay")[k].nunique().eq(1).all():
            raise ValueError(f"Inconsistent {k} within an assay.")
    d = d.sort_values(["cohort", "assay", "cid"]).reset_index(drop=True)
    d["query"] = d.nM.le(1000)
    strs = sorted(set(d.canonical) | set(d.parent))
    mapping = dict(zip(strs, workmap(nonstereo, strs, jobs)))
    d["C"] = d.canonical.map(mapping)
    d["P"] = d.parent.map(mapping)
    if not d.C.eq(d.achiral).all():
        raise ValueError("Non-stereo canonical SMILES disagree with input achiral structures.")
    d["diff"] = d.P.ne(d.C).astype("int8")
    strings = sorted(set(d.C) | set(d.loc[d["query"], "P"]))
    idx = {s: i for i, s in enumerate(strings)}
    d["pi"] = d.P.map(idx).fillna(-1).astype("int64")
    d["ci"] = d.C.map(idx)
    assert (d.loc[d["query"], "pi"] >= 0).all()
    return d, pd.DataFrame({"smiles": strings})


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.input, float_precision="round_trip", low_memory=False)
    d, smi = structure_inputs(data, args.jobs)
    save(d, args.out / "records.csv")
    save(smi, args.out / "strings.csv")
    meta = {"input": args.input.name, "source_sha256": sha(args.input),
            "records_sha256": sha(args.out / "records.csv"),
            "strings_sha256": sha(args.out / "strings.csv"),
            "strings": len(smi), "panels": d.assay.nunique(), "records": len(d),
            "queries": int(d["query"].sum()), "rdkit": rdBase.rdkitVersion}
    (args.out / "input.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta, flush=True)


def one_fingerprint(s):
    mol = Chem.MolFromSmiles(s)
    return tuple(DataStructs.BitVectToBinaryText(fp) for fp in (
        GENS[0].GetFingerprint(mol), GENS[1].GetFingerprint(mol), MACCSkeys.GenMACCSKeys(mol)))


def get_vectors(d, strings, args):
    vectors = {}
    if args.embeddings is not None:
        folder = args.embeddings
        check = pd.read_csv(folder / "strings.csv", keep_default_na=False).smiles
        if list(check) != strings:
            raise ValueError("Embedding string order mismatch")
        tq = pd.read_csv(folder / "token_quality.csv")
        if len(tq) != len(strings):
            raise ValueError("Token metadata do not cover every string.")
        ci, pi, query = d.ci.to_numpy(), d.pi.to_numpy(), d["query"].to_numpy()
        valid = tq.ok.to_numpy() == 1
        d["unsupported"] = (~valid[ci] | (query & ~valid[pi])).astype("int8")
        d["omit"] = d.groupby("assay").unsupported.transform("max")
        for k in ["chem_loss", "mol_loss", "atom_unknown"]:
            arr = tq[k].to_numpy(dtype=bool)
            d[k] = (arr[ci] | (query & arr[pi])).astype("int8")
        for k in ["chem", "mol", "atom"]:
            tok = tq[k + "_id"].to_numpy()
            d[k + "_collision"] = ((tok[ci] == tok[pi]) & d["diff"].eq(1) & query).astype("int8")
        d["chem_panel_loss"] = d.groupby("assay").chem_loss.transform("max")
        for method in PRIMARY[3:] + SUPPORT:
            file = folder / (method + ".npy")
            if method in SUPPORT and not file.exists():
                continue
            arr = np.load(file, mmap_mode="r", allow_pickle=False)
            if arr.ndim != 2 or len(arr) != len(strings):
                raise ValueError(f"{method}: malformed embedding matrix")
            vectors[method] = arr
    else:
        d["unsupported"] = d["omit"] = 0
    packed = workmap(one_fingerprint, strings, args.jobs)
    fps = {k: [DataStructs.CreateFromBinaryText(row[j]) for row in packed]
           for j, k in enumerate(FINGERPRINTS)}
    return {**fps, **vectors}


def similarity(vectors, method, ci, pi, q):
    """Return P and C vs a common C index. Inputs in this function contain no activity values."""
    if method in FINGERPRINTS:
        lib = [vectors[idx] for idx in ci]

        def score(indices):
            return np.array([DataStructs.BulkTanimotoSimilarity(vectors[idx], lib) for idx in indices])
    else:
        def unit(indices):
            mat = vectors[indices].astype("float64")
            norms = np.linalg.norm(mat, axis=1)
            if not (np.isfinite(norms) & (norms > 0)).all():
                raise ValueError(f"Bad row in {method} embedding matrix")
            return mat / norms[:, None]
        lib = unit(ci)

        def score(indices):
            return np.round(unit(indices) @ lib.T, 12)
    cc = score(ci[q])
    pc = cc.copy()
    different = pi[q] != ci[q]
    if different.any():
        pc[different] = score(pi[q[different]])
    changed = np.zeros(len(q), dtype=bool)
    if method in FINGERPRINTS:
        changed[different] = [vectors[pi[i]] != vectors[ci[i]] for i in q[different]]
    else:
        changed[different] = np.any(vectors[pi[q[different]]] != vectors[ci[q[different]]], axis=1)
    return pc, cc, changed


def shortlist(raw, q, allowed):
    """Check self against all registrations, then rank eligible candidates, numeric ID breaking ties."""
    self_scores = raw[np.arange(len(q)), q]
    unique = (raw >= self_scores[:, None]).sum(axis=1) == 1
    masked = np.where(allowed, raw, -np.inf)
    order = np.argsort(-masked, axis=1, kind="stable")[:, :21]
    vals = np.take_along_axis(masked, order, axis=1)
    if not np.isfinite(vals[:, :11]).all():
        raise ValueError("Need at least 11 eligible neighbours per query.")
    clear10 = vals[:, 9] > vals[:, 10]
    return order, vals, self_scores, unique, clear10


def panel_outcomes(g, methods, rank_writer, list_writer, top20):
    assert np.all(np.diff(g.cid.to_numpy()) > 0)
    nm = g.nM.to_numpy()
    q = np.flatnonzero(g["query"].to_numpy())
    if not len(q):
        raise ValueError("Every assay must have at least one eligible query.")
    co, aid = g.cohort.iloc[0], g.assay.iloc[0]
    meta = ["series", "cohort", "assay", "set", "compound", "cid", "endpoint", "patent",
            "uniprot", "target", "eaid", "nM", "same_key", "same_block", "new_target",
            "conservative", "diff", "chem_loss", "mol_loss", "atom_unknown", "chem_collision",
            "mol_collision", "atom_collision", "chem_panel_loss", "omit", "unsupported"]
    frame = g.iloc[q][[k for k in meta if k in g]].reset_index(drop=True)
    key, ach = g.source_block.to_numpy(), g.achiral.to_numpy()
    ci, pi = g.ci.to_numpy(), g.pi.to_numpy()
    allowed = (key[q, None] != key) & (ach[q, None] != ach)
    candidates = allowed.sum(1)
    if not (candidates >= 11).all():
        raise ValueError(f"Insufficient neighbours in {aid}")
    # The same floating point tolerance as R9; no display rounding enters the test.
    tenfold = (nm * 10 <= nm[q, None] + 1e-10) & allowed
    active = (nm <= 1000) & allowed
    opportunities = tenfold.sum(1)
    active_pool = active.sum(1)
    assert not (tenfold & ~active).any()
    metrics = dict(n_panel=np.full(len(q), len(g)), candidates=candidates,
                   active_pool=active_pool, opportunities=opportunities,
                   available=(opportunities > 0).astype("int8"),
                   random_miss=hypergeom.pmf(0, candidates, opportunities, 10))
    ids = g.compound.to_numpy().astype(object)
    short = {}
    for name, arr in methods.items():
        if name not in FINGERPRINTS and g.omit.iloc[0]:
            continue
        pc, cc, changed = similarity(arr, name, ci, pi, q)
        p, pv, ps, pu, pg = shortlist(pc, q, allowed)
        c, cv, cs, cu, cg = shortlist(cc, q, allowed)
        prefix = name + "_"
        all_unique, clear = pu & cu, pg & cg
        metrics[prefix + "u"] = all_unique.astype("int8")
        metrics[prefix + "clear"] = clear.astype("int8")
        metrics[prefix + "diff"] = changed.astype("int8")
        if name == "ECFP4" and "same_fp" in g:
            assert np.array_equal(changed, ~g.same_fp.to_numpy()[q].astype(bool))
        assert not (changed & (pi[q] == ci[q])).any()
        for k in [5, 10, 20]:
            pref = prefix if k == 10 else f"{name}_{k}_"
            a, b = p[:, :k], c[:, :k]
            both = a[:, :, None] == b[:, None, :]
            pa, ca = nm[a] <= 1000, nm[b] <= 1000
            lp, lc = pa & ~both.any(2), ca & ~both.any(1)
            hp = np.take_along_axis(tenfold, a, axis=1)
            hc = np.take_along_axis(tenfold, b, axis=1)
            usable = candidates >= k
            switch = hp.any(1) != hc.any(1)
            active_change = lp.any(1) | lc.any(1)
            for keyname, measure in [("changed", active_change), ("hitP", hp.any(1)), ("hitC", hc.any(1))]:
                metrics[pref + keyname] = measure.astype("int8") if usable.all() else np.where(usable, measure, np.nan)
            if k != 10:
                continue
            lost, gained = lp.sum(1), lc.sum(1)
            p_count, c_count = pa.sum(1), ca.sum(1)
            repl = 10 - both.any(2).sum(1)
            assert (p_count - c_count == lost - gained).all()
            assert not (switch & ~active_change).any()
            assert not ((hp.any(1) | hc.any(1)) & (opportunities == 0)).any()
            assert not (repl[~changed] > 0).any()
            assert (a[~changed] == b[~changed]).all()
            union = hp.any(1) | hc.any(1)
            size = 10 + repl
            def extend(ranks):
                selected = np.arange(ranks.shape[1])[None, :] < size[:, None]
                return (np.take_along_axis(tenfold, ranks, axis=1) & selected).any(1)
            values = {
                "lost": lost, "gained": gained, "repl": repl, "count": (p_count != c_count),
                "activeP": p_count, "activeC": c_count, "missedP": active_pool - p_count,
                "missedC": active_pool - c_count, "Pvalue": nm[a].min(1), "Cvalue": nm[b].min(1),
                "switch": switch, "both_hit": hp.any(1) & hc.any(1),
                "both_miss": ~union & (opportunities > 0), "Ponly": hp.any(1) & ~hc.any(1),
                "Conly": hc.any(1) & ~hp.any(1), "union": union,
                "extendP": extend(p), "extendC": extend(c),
                "nTenP": hp.sum(1), "nTenC": hc.sum(1),
                "lostTen": (lp & hp).sum(1), "gainedTen": (lc & hc).sum(1),
                "uP": pu, "uC": cu, "clearP": pg, "clearC": cg,
            }
            for suffix, val in values.items():
                metrics[prefix + suffix] = val.astype("int8") if val.dtype == bool else val
            if rank_writer is not None:
                for i, qi in enumerate(q):
                    def fmt(indices):
                        return "|".join(ids[indices])
                    def decimals(vals):
                        return "|".join(map(str, vals.tolist()))
                    rank_writer.writerow([co, aid, ids[qi], name, nm[qi], int(all_unique[i]),
                                          int(clear[i]), int(changed[i]), int(opportunities[i]), ps[i], cs[i],
                                          fmt(a[i]), fmt(b[i]), decimals(pv[i, :10]), decimals(cv[i, :10]),
                                          decimals(nm[a[i]]), decimals(nm[b[i]]),
                                          fmt(a[i, pa[i]]), fmt(b[i, ca[i]]), fmt(a[i, lp[i]]), fmt(b[i, lc[i]]),
                                          fmt(a[i, hp[i]]), fmt(b[i, hc[i]]),
                                          fmt(a[i, lp[i] & hp[i]]), fmt(b[i, lc[i] & hc[i]])])
        block = np.stack([p[:, :20], c[:, :20]], axis=1)
        if top20 is not None:
            if len(g) >= 65535:
                raise ValueError("Top 20 export needs a larger index dtype")
            padded = np.full((len(q), 2, 20), 65535, dtype="uint16")
            padded[:, :, :block.shape[2]] = block
            padded[np.broadcast_to(np.arange(20)[None, None, :] >= candidates[:, None, None],
                                   padded.shape)] = 65535
            top20[name].append(padded)
        short[name] = block
    if all(m in short for m in PRIMARY):
        metrics["unique"] = np.minimum.reduce([metrics[m + "_u"] for m in PRIMARY])
        metrics["clear"] = np.minimum.reduce([metrics[m + "_clear"] for m in PRIMARY])
        metrics["three_unique"] = np.minimum.reduce([metrics[m + "_u"] for m in ("ECFP4", "ChemBERTa", "MoLFormer")])
    if list_writer is not None:
        for i in np.flatnonzero((frame["diff"].to_numpy() == 1) & (opportunities > 0)):
            for j, side in enumerate("PC"):
                base = short["ECFP4"][i, j]
                for model in [m for m in PRIMARY if m in short] + ["OtherForm"]:
                    alt = short["ECFP4"][i, 1-j] if model == "OtherForm" else short[model][i, j]
                    for k in (5, 10, 20):
                        if candidates[i] < k:
                            continue
                        keep = k - k // 5
                        lead = base[:keep]
                        rest = alt[~np.isin(alt, lead)][:k-keep]
                        picks = np.concatenate([lead, rest])
                        assert len(set(picks)) == k and allowed[i, picks].all()
                        effective = set(picks) - set(base[:k])
                        h = tenfold[i]
                        b, v, r = (int(h[s].any()) for s in (base[:k], picks, alt[:k]))
                        if model == "ECFP4":
                            assert np.array_equal(picks, base[:k]) and b == v == r
                        list_writer.writerow([co, aid, ids[q[i]], side, model, k, int(metrics["ECFP4_u"][i]),
                                              b, v, int(v > b), int(v < b), r, int(r > b), int(r < b),
                                              len(effective), "|".join(ids[rest]), "|".join(ids[picks[h[picks]]])])
    return pd.concat([frame, pd.DataFrame(metrics)], axis=1)



RANK_FIELDS = [
    "cohort", "assay", "query", "method", "query_nM", "unique_first", "clear10",
    "vector_changed", "opportunities", "P_self", "C_self", "P_ids", "C_ids", "P_scores",
    "C_scores", "P_nM", "C_nM", "P_active_ids", "C_active_ids",
    "lost_active_ids", "gained_active_ids", "P_tenfold_ids", "C_tenfold_ids",
    "lost_tenfold_ids", "gained_tenfold_ids",
]
LIST_FIELDS = [
    "cohort", "assay", "query", "side", "method", "k", "first", "base", "hit", "gain",
    "loss", "replacement", "replacement_gain", "replacement_loss", "n_substitutions",
    "selected", "hybrid_tenfold_ids",
]


def run(args):
    import csv
    import gzip
    import io

    out = args.out
    manifest = json.loads((out / "input.json").read_text(encoding="utf-8"))
    if manifest["records_sha256"] != sha(out / "records.csv") or manifest["strings_sha256"] != sha(out / "strings.csv"):
        raise ValueError("Structure inputs changed since prepare")
    d = pd.read_csv(out / "records.csv", float_precision="round_trip", low_memory=False)
    strings = pd.read_csv(out / "strings.csv", keep_default_na=False).smiles.tolist()
    methods = get_vectors(d, strings, args)
    print("Representations", list(methods), flush=True)
    top = {k: [] for k in methods}
    all_frames = []
    groups = d.groupby(["cohort", "assay"], sort=False)
    coverage = groups.agg(records=("compound", "size"), queries=("query", "sum"),
                          long_records=("unsupported", "sum"), omit=("omit", "max")).reset_index()
    save(coverage, out / "coverage.csv")

    def writer(path):
        return io.TextIOWrapper(gzip.GzipFile(filename=path, mode="wb", compresslevel=3, mtime=0),
                                encoding="utf-8", newline="")

    with writer(out / "rankings.csv.gz") as rf, writer(out / "lists.csv.gz") as lf:
        rw = csv.writer(rf, lineterminator="\n")
        lw = csv.writer(lf, lineterminator="\n")
        rw.writerow(RANK_FIELDS)
        lw.writerow(LIST_FIELDS)
        for j, (_, g) in enumerate(groups, 1):
            all_frames.append(panel_outcomes(g, methods, rw, lw, top))
            if j % 25 == 0:
                print("ranked", j, "of", len(groups), "panels", flush=True)
    q = pd.concat(all_frames, ignore_index=True)
    if args.embeddings and "unique" not in q:
        # Every panel is overlength, allow only fingerprints.
        for key in ["unique", "clear", "three_unique"]:
            q[key] = np.nan
    if args.embeddings:
        q["model_eligible"] = (q["diff"].eq(1) & q.available.eq(1) & q.omit.eq(0)).astype("int8")
    q["primary"] = q.ECFP4_u
    q["fp_opportunity"] = (q.primary.eq(1) & q.ECFP4_diff.eq(1) & q.available.eq(1)).astype("int8")
    if "same_key" in q:
        q["strict"] = (q.primary.eq(1) & q.same_key.eq(1) & q.ECFP4_clear.eq(1)).astype("int8")
    save(q, out / "queries.csv.gz")
    assert len(q) == d["query"].sum()
    arrays = {k: np.concatenate(v, axis=0) for k, v in top.items() if v}
    for k, arr in arrays.items():
        assert len(arr) == (len(q) if k in FINGERPRINTS else q.omit.eq(0).sum())
    np.savez_compressed(out / "top20.npz", **arrays)
    manifest.update(methods=list(methods), panels_overlength=int(coverage.omit.sum()),
                    primary=int(q.ECFP4_u.sum()), primary_changed=int((q.ECFP4_u * q.ECFP4_changed).sum()),
                    primary_switch=int((q.ECFP4_u * q.ECFP4_switch).sum()),
                    fp_opportunity=int(q.fp_opportunity.sum()))
    if args.embeddings:
        manifest.update(model_eligible=int(q.model_eligible.sum()))
    (out / "results.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(manifest, flush=True)



def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for cmd in ["prepare", "run"]:
        a = sub.add_parser(cmd)
        a.add_argument("--out", type=Path, required=True)
        a.add_argument("--jobs", type=int, default=4)
        if cmd == "prepare":
            a.add_argument("--input", type=Path, required=True)
        else:
            a.add_argument("--embeddings", type=Path, help="Use all valid encoder files when supplied")
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
