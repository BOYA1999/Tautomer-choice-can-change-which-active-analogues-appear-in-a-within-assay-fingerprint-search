"""Exploratory perturbation of the query drawing in one DGAT2 assay.

The alternate drawing is generated in silico and carries no separate
measurement. All potency labels belong to the original registrations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

HERE = Path(__file__).resolve().parent
METHODS = ["ECFP4", "ECFP6", "MACCS", "ChemBERTa", "MoLFormer",
           "ChemAtom", "ChemMean", "MolCore", "TokenCount"]
ASSAY = "US12630528_1618_1_Q96PD7_IC50"
CORE_SHA256 = "04637530828b46c44f493be6b2c2019bef5383a79dc94cfb23b01d690411d574"


def sha(p):
    with p.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(df, path):
    extra = {"compression": {"method": "gzip", "mtime": 0}} if path.suffix == ".gz" else {}
    df.to_csv(path, index=False, lineterminator="\n", **extra)


def read(p):
    return pd.read_csv(p, low_memory=False, float_precision="round_trip")


def achiral(m):
    m = Chem.Mol(m)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m, canonical=True)


def heavy_graph(m):
    """Canonical, element- and isotope-labelled heavy graph with untyped edges."""
    g = Chem.RWMol()
    index = {}
    for a in m.GetAtoms():
        if a.GetAtomicNum() > 1:
            node = Chem.Atom(a.GetAtomicNum())
            node.SetNoImplicit(True)
            node.SetIsotope(a.GetIsotope())
            index[a.GetIdx()] = g.AddAtom(node)
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in index and j in index:
            g.AddBond(index[i], index[j], Chem.BondType.SINGLE)
    g.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(g, canonical=True, allBondsExplicit=True)


def characterize(s, core):
    # No registration ID, assay label or activity is passed to this function.
    m = Chem.MolFromSmiles(s)
    assert achiral(m) == s
    te = core.new_tautomer_enumerator(max_tautomers=16)
    family = te.Enumerate(m)
    variants = {}
    for item in family:
        name = achiral(item)
        if name != s:
            variants[name] = int(te.ScoreTautomer(item))
    ordered = sorted(variants, key=lambda x: (-variants[x], x))
    canonical_key = Chem.MolToInchiKey(m)
    assert canonical_key
    row = {"canonical_achiral": s, "canonical_achiral_key": canonical_key,
           "canonical_score": te.ScoreTautomer(m), "enumerated": len(family),
           "enumeration_status": str(family.status), "alternatives": len(ordered),
           "selected": "", "selected_key": "", "selected_score": None,
           "selected_rank": None, "same_achiral_full_key": None, "same_achiral_block": None}
    candidates = []
    for j, alt in enumerate(ordered, 1):
        t = Chem.MolFromSmiles(alt)
        assert t is not None and achiral(t) == alt
        key = Chem.MolToInchiKey(t)
        checks = dict(same_formula=rdMolDescriptors.CalcMolFormula(t) == rdMolDescriptors.CalcMolFormula(m),
                      same_charge=Chem.GetFormalCharge(t) == Chem.GetFormalCharge(m),
                      same_heavy_graph=heavy_graph(t) == heavy_graph(m),
                      recanonicalizes=achiral(te.Canonicalize(t)) == s,
                      reprepares=core.standardize_smiles(alt, tautomer=True) == s)
        passed = all(checks.values())
        choose = passed and not row["selected"]
        candidates.append(dict(canonical_achiral=s, alternative=alt, score=variants[alt],
                               score_order=j, **checks, valid=passed, selected=choose))
        if choose:
            assert key
            row.update(selected=alt, selected_key=key, selected_score=variants[alt], selected_rank=j,
                       same_achiral_full_key=(key == canonical_key),
                       same_achiral_block=(key[:14] == canonical_key[:14]))
    return row, candidates


def prepare(args, core):
    data = read(args.input)
    d = data[(data.cohort == "temporal") & (data.assay == ASSAY)].copy().sort_values("mid")
    assert len(d) and d.mid.is_unique and d.uniprot.eq("Q96PD7").all() and d.endpoint.eq("IC50").all()
    for col in ["parent", "canonical"]:
        assert d[col].map(lambda s: achiral(Chem.MolFromSmiles(s))).eq(d.achiral).all()
    d["duplicate_achiral"] = d.duplicated("achiral", keep=False)
    # Generate one deterministic family per distinct drawing, before selecting active queries.
    rows, audit = [], []
    for s in sorted(set(d.achiral)):
        result, candidates = characterize(s, core)
        rows.append(result)
        audit.extend(candidates)
    fam = pd.DataFrame(rows)
    write(fam, args.out / "families.csv")
    write(pd.DataFrame(audit), args.out / "alternative_checks.csv.gz")
    d = d.merge(fam, left_on="achiral", right_on="canonical_achiral", validate="many_to_one")
    d["query"] = d.nM.le(1000)
    d["perturbed"] = d["query"] & d.selected.ne("")
    info = d[["assay", "compound", "nM", "query", "duplicate_achiral", "perturbed",
              "parent", "canonical", "canonical_achiral", "selected", "canonical_achiral_key",
              "selected_key", "same_achiral_full_key", "enumerated", "enumeration_status"]]
    write(info.rename(columns={"parent": "observed_parent", "canonical": "observed_canonical",
                               "nM": "registered_IC50_nM"}), args.out / "registrations.csv")
    # Only the P query string will be substituted. The candidate index always uses C.
    z = d[["compound", "assay", "mid", "set", "target", "patent", "eaid", "endpoint", "uniprot",
           "source_block", "achiral", "nM", "duplicate_achiral"]].copy()
    z["parent"] = d.selected.where(d.perturbed, d.achiral)
    z["canonical"] = d.achiral
    for col, other in [("same_key", "same_achiral_full_key"), ("same_block", "same_achiral_block")]:
        z[col] = d[other].where(d.perturbed, True).astype(bool)
    assert z.canonical.eq(d.achiral).all() and z.nM.eq(d.nM).all()
    print("Prepared", len(z), "registrations,", int(d["query"].sum()), "queries,",
          int(d.perturbed.sum()), "generated pairs,", int(z.duplicate_achiral.sum()),
          "members of nonunique achiral groups", flush=True)
    return z


def verify_rankings(d, path, observed=None):
    ranks = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    assert len(ranks) == len(METHODS) * d.nM.le(1000).sum()
    assert not ranks.duplicated(["method", "query"]).any()
    data = d.set_index("compound")
    nm = data.nM.to_dict()
    for r in ranks.itertuples():
        hit = r.query
        assert nm[hit] == r.query_nM
        for side in "PC":
            ids = getattr(r, side + "_ids").split("|")
            assert len(ids) == len(set(ids)) == 10
            assert all(data.at[i, "source_block"] != data.at[hit, "source_block"]
                       and data.at[i, "achiral"] != data.at[hit, "achiral"] for i in ids)
            assert [nm[i] for i in ids] == list(map(float, getattr(r, side + "_nM").split("|")))
            wanted = [i for i in ids if nm[i] * 10 <= nm[hit] + 1e-10]
            assert "|".join(wanted) == getattr(r, side + "_tenfold_ids")
    counts = {"shortlists_checked": int(2 * len(ranks))}
    if observed is not None:
        ref = read(observed)
        keys = ["query", "method"]
        ref = ref[ref.assay.eq(ASSAY)].set_index(keys)
        candidate = ranks.set_index(keys)
        ref = ref.loc[candidate.index]
        assert ref.P_ids.eq(ref.C_ids).all()
        assert ref.C_ids.eq(candidate.C_ids).all(), "Canonical rankings differ from observed panel."
        counts["canonical_top10_identical_to_observed"] = len(candidate)
    return counts


def summarize(q, panel):
    assert q.omit.eq(0).all()
    control = q["diff"].eq(0)
    for name in METHODS:
        assert q.loc[control, name + "_repl"].eq(0).all()
    exposed = ~control
    rows = []
    sets = {"generated": exposed,
            "generated_same_key": exposed & q.same_key.eq(True),
            "generated_ECFP4_unique_first": exposed & q.ECFP4_u.eq(1),
            "generated_ECFP4_strict": exposed & q.strict.eq(1),
            "generated_common_unique_first": exposed & q.unique.eq(1),
            "unchanged_control": control}
    for group, keep in sets.items():
        z = q[keep]
        opportunity = z[z.available.eq(1)]
        for method in METHODS:
            m, v = (part.filter(regex="^" + method + "_").rename(columns=lambda s: s[len(method) + 1:])
                    for part in [z, opportunity])
            assert (v.hitP + v.hitC == v.both_hit * 2 + v["switch"]).all()
            assert (v.both_hit + v.both_miss + v["switch"]).eq(1).all()
            rows.append(dict(panel=panel, queries=group, method=method, n=len(m),
                             self_unique_both=m.u.sum(), clear_both=m.clear.sum(),
                             active_changed=m.changed.sum(), dropped_active_from_C=m.gained.gt(0).sum(),
                             dropped_active_from_P=m.lost.gt(0).sum(), replacements=m.repl.sum(),
                             eligible_tenfold=len(v), P_hits=v.hitP.sum(), C_hits=v.hitC.sum(),
                             P_only=v.Ponly.sum(), C_only=v.Conly.sum(), switched=v["switch"].sum(),
                             both_hits=v.both_hit.sum(), both_misses=v.both_miss.sum(),
                             mean_detection_pct=(50 * (v.hitP + v.hitC).mean()) if len(v) else None))
    return rows


def evaluate(args, d, name):
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    d = d.copy()
    d["cohort"] = "simulated_" + name
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        temp = Path(tmp)
        run = temp / "run"
        cache = temp / "cache"
        write(d, temp / "simulated_inputs.csv")

        def call(script, *options):
            subprocess.run([sys.executable, "-B", str(script), *map(str, options)], check=True)

        call(args.metrics, "prepare", "--input", temp / "simulated_inputs.csv", "--out", run, "--jobs", 1)
        call(args.embed, "--af4", args.af4, "--models", args.models, "--strings", run / "strings.csv",
             "--out", cache)
        call(args.metrics, "run", "--out", run, "--embeddings", cache, "--jobs", 1)
        q = read(run / "queries.csv.gz")
        checked = verify_rankings(d, run / "rankings.csv.gz", args.observed if name == "all" else None)
        rows = summarize(q, name)
        for src in [run / "queries.csv.gz", run / "rankings.csv.gz", run / "results.json",
                    cache / "model_manifest.json", cache / "strings.csv", cache / "token_quality.csv"]:
            shutil.copyfile(src, out / src.name)
        counts = dict(records=len(d), queries=len(q), generated=int(q["diff"].sum()),
                      generated_with_shared_key=int((q["diff"] & q.same_key).sum()),
                      generated_chem_token_collision=int(q.chem_collision.sum()), **checked)
        return rows, counts


def main():
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--observed", type=Path, required=True, help="Original R10 rankings.csv.gz")
    p.add_argument("--af2", type=Path, required=True)
    p.add_argument("--af4", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--metrics", type=Path, default=HERE.parent / "metrics/evaluate.py")
    p.add_argument("--embed", type=Path, default=HERE.parent / "models/embed_patents.py")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    core_file = args.af2 / "code/lib_core.py"
    assert sha(core_file) == CORE_SHA256
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(core_file.parent))
    import lib_core
    assert Path(lib_core.__file__).resolve() == core_file.resolve()
    d = prepare(args, lib_core)
    info = {"assay": ASSAY, "rdkit": rdBase.rdkitVersion, "sha256": {
        x.name: sha(x) for x in [args.input, args.observed, core_file, args.embed, args.metrics, Path(__file__)]}}
    rows = []
    for name, z in [("all", d), ("no_duplicate_groups", d[~d.duplicate_achiral])]:
        result, counts = evaluate(args, z, name)
        rows.extend(result)
        info[name] = counts
        print(name, counts, flush=True)
    write(pd.DataFrame(rows), args.out / "summary.csv")
    (args.out / "checks.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
