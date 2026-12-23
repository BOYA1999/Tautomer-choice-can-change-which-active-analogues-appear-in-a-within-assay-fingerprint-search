"""Structure standardisation, equivalent-input generation and fingerprints."""
from __future__ import annotations

import hashlib
import os
import random

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')

FP_NAMES = ['ecfp4', 'ecfp6', 'maccs', 'atompair', 'torsion', 'rdkit']

_GENS = {
    'ecfp4': lambda: rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048),
    'ecfp6': lambda: rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048),
    'atompair': lambda: rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048),
    'torsion': lambda: rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048),
    'rdkit': lambda: rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048),
}

_SINGLETONS = {}


def _single(key, factory):
    obj = _SINGLETONS.get(key)
    if obj is None:
        obj = factory()
        _SINGLETONS[key] = obj
    return obj


def _uncharger():
    return _single('uncharger', rdMolStandardize.Uncharger)


def new_tautomer_enumerator(max_tautomers: int = 16):
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(max_tautomers)
    te.SetMaxTransforms(1000)
    return te


def standardize_mol(mol, tautomer: bool = True):
    if mol is None:
        return None
    try:
        m = rdMolStandardize.Cleanup(mol)
        if m is None:
            return None
        m = rdMolStandardize.DisconnectOrganometallics(m)
        if m is None:
            return None
        m = rdMolStandardize.FragmentParent(m)
        if m is None:
            return None
        m = _uncharger().uncharge(m)
        if m is None:
            return None
        if tautomer:
            m = _single('te', new_tautomer_enumerator).Canonicalize(m)
        if m is None or m.GetNumAtoms() == 0:
            return None
        Chem.SanitizeMol(m)
        return m
    except Exception:
        return None


def standardize_smiles(smiles: str, tautomer: bool = True):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    m = standardize_mol(m, tautomer=tautomer)
    return None if m is None else Chem.MolToSmiles(m)


def family_smiles(mol, te=None, cap: int = 8):
    if mol is None:
        return [None]
    te = te or _single('te', new_tautomer_enumerator)
    try:
        canon = te.Canonicalize(mol)
        out = [Chem.MolToSmiles(canon)]
        seen = {out[0]}
        scored = []
        for t in te.Enumerate(mol):
            s = Chem.MolToSmiles(t)
            if s in seen:
                continue
            seen.add(s)
            scored.append((te.ScoreTautomer(t), s))
        scored.sort(key=lambda x: (-x[0], x[1]))
        for _, s in scored:
            if len(out) >= cap:
                break
            out.append(s)
        return out
    except Exception:
        try:
            return [Chem.MolToSmiles(mol)]
        except Exception:
            return [None]


# --------------------------------------------------------------------------- #
# equivalent-representation transformations
# --------------------------------------------------------------------------- #
_DEPROT_SMARTS = [
    ('[CX3](=O)[OX2H1]', 2),
    ('[SX4](=O)(=O)[NX3H1]', 3),
    ('[SX4](=O)(=O)[OX2H1]', 3),
    ('[OX2H1]c1nnn[nH]1', 0),
]
_BASE_SMARTS = [
    ('[NX3;H2,H1,H0;!$(N[C,S,P]=O);!$(Nc);!$([N+])]', 0),
    ('[nX2;+0;H0;$(n1ccccc1)]', 0),
    ('[nX2;+0;H0]', 0),
]


def _valid_charge_edit(original, m, charge_delta):
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return False
    original_h = sum(a.GetTotalNumHs() for a in original.GetAtoms())
    edited_h = sum(a.GetTotalNumHs() for a in m.GetAtoms())
    return (Chem.GetFormalCharge(m) - Chem.GetFormalCharge(original) == charge_delta
            and edited_h - original_h == charge_delta
            and Descriptors.NumRadicalElectrons(m) == 0)


def _deprotonate(mol):
    for smarts, which in _DEPROT_SMARTS:
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            continue
        m0 = Chem.Mol(mol)
        for match in m0.GetSubstructMatches(patt):
            m = Chem.Mol(mol)
            idxs = [match[which]] if 0 <= which < len(match) else []
            if not idxs:
                idxs = [i for i in match if m.GetAtomWithIdx(i).GetSymbol() == 'N'
                        and m.GetAtomWithIdx(i).GetTotalNumHs() > 0]
            for i in idxs:
                a = m.GetAtomWithIdx(i)
                nh = a.GetTotalNumHs()
                if nh < 1:
                    continue
                a.SetFormalCharge(a.GetFormalCharge() - 1)
                a.SetNoImplicit(True)
                a.SetNumExplicitHs(max(0, nh - 1))
                if not _valid_charge_edit(mol, m, -1):
                    continue
                return Chem.MolToSmiles(m)
    return None


def _protonate(mol):
    """Protonate the most basic site (H count read before hiding implicit H)."""
    for smarts, _ in _BASE_SMARTS:
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            continue
        m0 = Chem.Mol(mol)
        for match in m0.GetSubstructMatches(patt):
            m = Chem.Mol(mol)
            i = match[0]
            a = m.GetAtomWithIdx(i)
            if a.GetFormalCharge() != 0:
                continue
            nh = a.GetTotalNumHs()          # <-- read before SetNoImplicit
            if nh < 0:
                continue
            a.SetFormalCharge(1)
            a.SetNoImplicit(True)
            a.SetNumExplicitHs(nh + 1)
            if not _valid_charge_edit(mol, m, 1):
                continue
            return Chem.MolToSmiles(m)
    return None


def variant_tautomer(mol, te, seed, cap: int = 8):
    fam = family_smiles(mol, te=te, cap=cap)
    alts = fam[1:]
    if not alts:
        return None
    return random.Random(seed).choice(alts)


def variant_charge(mol, seed):
    out = []
    d = _deprotonate(mol)
    if d:
        out.append(d)
    p = _protonate(mol)
    if p:
        out.append(p)
    if not out:
        return None
    return random.Random(seed).choice(out)


def variant_stereo(mol, seed):
    m = Chem.Mol(mol)
    n = sum(1 for a in m.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED)
    n += sum(1 for b in m.GetBonds() if b.GetStereo() != Chem.BondStereo.STEREONONE)
    if n == 0:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def variant_salt(mol, seed):
    dep = _deprotonate(mol)
    if dep:
        m = Chem.MolFromSmiles(dep)
        na = Chem.MolFromSmiles('[Na+]')
        if m is not None and na is not None:
            return Chem.MolToSmiles(Chem.CombineMols(m, na))
    pro = _protonate(mol)
    if pro:
        m = Chem.MolFromSmiles(pro)
        cl = Chem.MolFromSmiles('[Cl-]')
        if m is not None and cl is not None:
            return Chem.MolToSmiles(Chem.CombineMols(m, cl))
    return None


def variant_shuffle(mol, seed):
    rng = random.Random(seed)
    try:
        order = list(range(mol.GetNumAtoms()))
        rng.shuffle(order)
        return Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False,
                                isomericSmiles=True)
    except Exception:
        return None


VARIANT_KINDS = ['tautomer', 'charge', 'stereo', 'salt', 'shuffle']


def make_variants(mol, te, seed_key: str):
    seed = int(hashlib.md5(seed_key.encode()).hexdigest()[:8], 16)
    return {
        'tautomer': variant_tautomer(mol, te, seed),
        'charge': variant_charge(mol, seed),
        'stereo': variant_stereo(mol, seed),
        'salt': variant_salt(mol, seed),
        'shuffle': variant_shuffle(mol, seed),
    }


# --------------------------------------------------------------------------- #
# fingerprints
# --------------------------------------------------------------------------- #
def fp_bits(mol, name: str, unpacked: bool = True):
    import numpy as np
    if mol is None:
        return None
    try:
        if name == 'maccs':
            bv = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
        else:
            bv = _single(name, _GENS[name]).GetFingerprint(mol)
        if unpacked:
            arr = np.zeros(bv.GetNumBits(), dtype=np.int64)
            DataStructs.ConvertToNumpyArray(bv, arr)
            return arr.astype(np.uint8)
        return np.frombuffer(bv.ToBitString().encode(), dtype=np.uint8) - ord('0')
    except Exception:
        return None


def fp_dim(name: str) -> int:
    return 167 if name == 'maccs' else 2048


def pool_bits(mat, method: str):
    import numpy as np
    if mat.shape[0] == 1:
        return mat[0]
    if method == 'union':
        return (mat.max(axis=0) > 0).astype(np.uint8)
    if method == 'majority':
        return (mat.sum(axis=0, dtype=np.int32) >= mat.shape[0] / 2.0).astype(np.uint8)
    raise ValueError(method)
