"""Independent endpoint and ordered ECFP4 validation for the new patent panels."""
from functools import lru_cache
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

ecfp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)


@lru_cache(maxsize=None)
def fingerprint(s):
    mol = Chem.MolFromSmiles(s)
    Chem.RemoveStereochemistry(mol)
    return int(ecfp.GetFingerprint(mol).ToBitString(), 2)


def tanimoto(a, b):
    return (a & b).bit_count() / (a | b).bit_count()


def split(s):
    return [] if not s else s.split("|")


def validate(out):
    q = pd.read_csv(out / "queries.csv.gz", float_precision="round_trip").set_index(["assay", "compound"])
    assert q.index.is_unique
    data = pd.read_csv(out / "records.csv", float_precision="round_trip")
    rec = {a: g.set_index("compound") for a, g in data.groupby("assay")}
    regs = {}
    for aid, g in rec.items():
        regs[aid] = {idx: (row.source_block, row.achiral, int(row.cid), row.nM, fingerprint(row.canonical))
                     for idx, row in g.iterrows()}
    ranks = pd.read_csv(out / "rankings.csv.gz", keep_default_na=False, float_precision="round_trip")
    assert not ranks.duplicated(["assay", "query", "method"]).any()
    assert len(ranks[ranks.method == "ECFP4"]) == len(q)
    ecfp_lists = 0
    selected = {}
    qdict = q.to_dict("index")
    for r in ranks.itertuples(index=False):
        panel = regs[r.assay]
        item = qdict[(r.assay, r.query)]
        m = r.method
        src, ach, _, nm, _fp = panel[r.query]
        assert r.query_nM == nm == item["nM"]
        ids = []
        active = []
        outcomes = []
        for side in "PC":
            order = split(getattr(r, side + "_ids"))
            assert len(order) == len(set(order)) == 10
            assert all(panel[i][0] != src and panel[i][1] != ach for i in order)
            assert [panel[i][3] for i in order] == list(map(float, split(getattr(r, side + "_nM"))))
            scores = list(map(float, split(getattr(r, side + "_scores"))))
            assert sorted(range(10), key=lambda i: (-scores[i], panel[order[i]][2])) == list(range(10))
            ids.append(set(order))
            act = [i for i in order if panel[i][3] <= 1000]
            hit = [i for i in order if 10 * panel[i][3] <= nm + 1e-10]
            active.append(set(act))
            outcomes.append(set(hit))
            assert act == split(getattr(r, side + "_active_ids"))
            assert hit == split(getattr(r, side + "_tenfold_ids"))
            assert item[m + "_active" + side] == len(act)
            assert item[m + "_hit" + side] == int(bool(hit))
            assert item[m + "_missed" + side] == item["active_pool"] - len(act)
            selected[r.assay, r.query, m, side] = order
            if m != "ECFP4":
                continue
            qfp = fingerprint(rec[r.assay].at[r.query, "parent"]) if side == "P" else _fp
            sims = {i: tanimoto(qfp, v[4]) for i, v in panel.items()}
            other = [i for i, v in panel.items() if src != v[0] and ach != v[1]]
            independent = sorted(other, key=lambda i: (-sims[i], panel[i][2]))
            assert sum(panel[i][3] <= 1000 for i in other) == item["active_pool"]
            assert sum(panel[i][3] * 10 <= nm + 1e-10 for i in other) == item["opportunities"]
            assert independent[:10] == order
            assert [sims[i] for i in order] == scores
            assert item["ECFP4_u" + side] == int(all(sims[r.query] > sims[i] for i in panel if i != r.query))
            assert item["ECFP4_clear" + side] == int(sims[independent[9]] > sims[independent[10]])
            ecfp_lists += 1
        assert item[m + "_lost"] == len(active[0] - active[1])
        assert item[m + "_gained"] == len(active[1] - active[0])
        assert item[m + "_changed"] == int(active[0] != active[1])
        assert item[m + "_repl"] == len(ids[0] - ids[1])
        assert item[m + "_switch"] == int(bool(outcomes[0]) != bool(outcomes[1]))
        assert set(split(r.lost_active_ids)) == active[0] - active[1]
        assert set(split(r.gained_active_ids)) == active[1] - active[0]
        assert set(split(r.lost_tenfold_ids)) == outcomes[0] - outcomes[1]
        assert set(split(r.gained_tenfold_ids)) == outcomes[1] - outcomes[0]
    hybrid = pd.read_csv(out / "lists.csv.gz", keep_default_na=False)
    hybrid = hybrid.loc[hybrid.k.eq(10)]
    for r in hybrid.itertuples(index=False):
        v = regs[r.assay]
        base = selected[r.assay, r.query, "ECFP4", r.side]
        if r.method == "OtherForm":
            supplement = selected[r.assay, r.query, "ECFP4", "P" if r.side == "C" else "C"]
        else:
            supplement = selected[r.assay, r.query, r.method, r.side]
        new = list(dict.fromkeys(base[:8] + supplement))[:10]
        assert len(new) == 10 and new[-2:] == split(r.selected)
        def success(order):
            return int(min(v[i][3] for i in order) * 10 <= v[r.query][3] + 1e-10)
        initial, combined, full = map(success, (base, new, supplement))
        assert initial == r.base and combined == r.hit and full == r.replacement
        assert r.gain == int(combined > initial) and r.loss == int(combined < initial)
        assert r.replacement_gain == int(full > initial) and r.replacement_loss == int(full < initial)
    result = dict(panels=len(rec), queries=len(q), ecfp4_lists_independent=ecfp_lists,
                  all_lists_endpoints=2 * len(ranks), checks_by_method=ranks.method.value_counts().mul(2).to_dict(),
                  hybrid_at_ten=len(hybrid), passed=True)
    print(result)
    (out / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    validate(ap.parse_args().out)
