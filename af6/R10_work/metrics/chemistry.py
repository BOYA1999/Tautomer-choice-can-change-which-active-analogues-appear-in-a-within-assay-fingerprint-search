"""Check the chemistry of each observed P/C comparison with differing non-stereo inputs.

Records are re-prepared in deposited atom order. Enumeration is a check of graph
interconversion under RDKit rules, not a prediction of solution populations.
"""
import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize as std

from evaluate import save


def enumerator(cap):
    te = std.TautomerEnumerator()
    te.SetMaxTautomers(cap)
    te.SetMaxTransforms(1000)
    return te


def explicit_stereo(mol):
    return sum(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()) + sum(
        b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds())


def connectivity(mol):
    atoms = [(a.GetAtomicNum(), a.GetIsotope()) for a in mol.GetAtoms()]
    bonds = sorted(tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds())
    return atoms, bonds


def label(mol):
    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    return Chem.MolToSmiles(copy)


def reciprocal(p, c, te):
    forward, reverse = te.Enumerate(p), te.Enumerate(c)
    c_in_p = Chem.MolToSmiles(c) in {Chem.MolToSmiles(m) for m in forward}
    p_in_c = Chem.MolToSmiles(p) in {Chem.MolToSmiles(m) for m in reverse}
    return dict(forward=int(c_in_p), reverse=int(p_in_c), reciprocal=int(c_in_p and p_in_c),
                forms_P=len(forward), forms_C=len(reverse), status_P=str(forward.status),
                status_C=str(reverse.status))


def analyse(r, te16, te256, uncharger):
    source = Chem.MolFromSmiles(r.source_smiles)
    p = uncharger.uncharge(std.FragmentParent(std.DisconnectOrganometallics(std.Cleanup(source))))
    c = te16.Canonicalize(p)
    Chem.SanitizeMol(p)
    Chem.SanitizeMol(c)
    assert Chem.MolToSmiles(p) == r.parent and Chem.MolToSmiles(c) == r.canonical
    same_graph = connectivity(p) == connectivity(c)
    assert same_graph
    keys = [Chem.MolToInchiKey(m) for m in (p, c)]
    assert keys == [r.p_key, r.c_key] and all(keys)
    assert (keys[0] == keys[1]) == bool(r.same_key)
    formulas = [rdMolDescriptors.CalcMolFormula(m) for m in (p, c)]
    charges = [Chem.GetFormalCharge(m) for m in (p, c)]
    assert formulas[0] == formulas[1] and charges[0] == charges[1]
    h = []
    aromatic = True
    for a, b in zip(p.GetAtoms(), c.GetAtoms()):
        delta = b.GetTotalNumHs() - a.GetTotalNumHs()
        if delta:
            aromatic = aromatic and a.GetIsAromatic() and b.GetIsAromatic()
            h.append((delta, a.GetIdx(), a.GetSymbol()))
    single = sorted(t[0] for t in h) == [-1, 1]
    change = "-".join(t[2] for t in sorted(h)) if single else ("multiple" if h else "none")
    shared = single and any(all(t[1] in ring for t in h) for ring in p.GetRingInfo().AtomRings())
    meta = dict(cohort=r.cohort, assay=r.assay, compound=r.compound, primary=r.primary,
                changed=r.ECFP4_changed, clear10=r.ECFP4_clear, switch=r.ECFP4_switch,
                fp_opportunity=r.fp_opportunity, model_eligible=r.model_eligible,
                formula=formulas[0], formal_charge=charges[0], same_formula=int(formulas[0] == formulas[1]), same_charge=int(charges[0] == charges[1]),
                same_graph=int(same_graph), p_key=keys[0], c_key=keys[1], same_key=int(keys[0] == keys[1]),
                stereo_P=explicit_stereo(p), stereo_C=explicit_stereo(c),
                no_assigned_stereo=int(not (explicit_stereo(p) or explicit_stereo(c))),
                single_H=int(single), donor_acceptor=change, aromatic_both=int(single and aromatic),
                same_ring=int(shared), delta_H="|".join(f"{t[2]}{t[1]+1}:{t[0]:+}" for t in sorted(h)),
                mapped_parent=label(p), mapped_canonical=label(c))
    # Starting from the deposited order reproduces the study's enumerator inputs.
    meta.update(reciprocal(p, c, te256))
    Chem.RemoveStereochemistry(p)
    Chem.RemoveStereochemistry(c)
    assert Chem.MolToSmiles(p) == r.P and Chem.MolToSmiles(c) == r.C
    meta.update({"achiral_" + k: v for k, v in reciprocal(p, c, te256).items()})
    meta["same_key_achiral"] = int(Chem.MolToInchiKey(p) == Chem.MolToInchiKey(c))
    meta["strict_identity"] = int(meta["same_key"] and meta["no_assigned_stereo"] and
                                  meta["reciprocal"] and meta["achiral_reciprocal"] and
                                  len(Chem.GetMolFrags(p)) == len(Chem.GetMolFrags(c)) == 1)
    return meta


def verify(out):
    data = pd.read_csv(out / "records.csv", float_precision="round_trip")
    q = pd.read_csv(out / "queries.csv.gz", float_precision="round_trip")
    cols = ["cohort", "assay", "compound", "primary", "ECFP4_changed", "ECFP4_clear",
            "ECFP4_switch", "fp_opportunity", "model_eligible"]
    q = q.loc[q["diff"].eq(1), cols]
    rows = q.merge(data, on=["cohort", "assay", "compound"], how="left", validate="one_to_one")
    assert rows["query"].all() and rows["diff"].eq(1).all()
    a, b, uncharger = enumerator(16), enumerator(256), std.Uncharger()
    result = pd.DataFrame([analyse(r, a, b, uncharger) for r in rows.itertuples(index=False)])
    save(result, out / "chemistry.csv.gz")
    if result.empty:
        return
    cases = result[result.primary.eq(1) & result.switch.eq(1)]
    save(cases, out / "switch_chemistry.csv")
    indicators = ["same_graph", "same_charge", "same_formula", "same_key", "no_assigned_stereo",
                  "reciprocal", "achiral_reciprocal", "same_key_achiral", "strict_identity", "single_H",
                  "aromatic_both", "same_ring"]
    tables = []
    for name, group in [("different_strings", result), ("primary_different", result[result.primary.eq(1)]),
                        ("primary_active_change", result[result.primary.eq(1) & result.changed.eq(1)]),
                        ("primary_tenfold_switch", cases), ("model_eligible", result[result.model_eligible.eq(1)])]:
        tables.append(dict(group=name, rdkit=rdBase.rdkitVersion, n=len(group),
                           **group[indicators].sum().astype(int).to_dict()))
    counts = pd.DataFrame(tables)
    save(counts, out / "chemistry_counts.csv")
    print(counts.to_string(index=False))
    print(cases[["compound", "strict_identity", "donor_acceptor", "same_ring", "aromatic_both",
                 "forms_P", "forms_C", "status_P", "status_C"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    verify(p.parse_args().out)
