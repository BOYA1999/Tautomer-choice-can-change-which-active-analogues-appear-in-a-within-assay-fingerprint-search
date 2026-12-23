"""Prepare the two query drawings and the achiral ECFP4 representation."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize as std
from rdkit.Chem.Scaffolds import MurckoScaffold


_ECFP4 = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=False
)


@dataclass(frozen=True)
class Prepared:
    """Scalar preparation record suitable for serialization with dataclasses.asdict.

    source_block is taken before cleanup or fragment selection. parent and
    canonical are isomeric SMILES. achiral is the stereo-stripped canonical
    tautomer. The two scaffold strings and nitrogen-ring flags refer to it.
    hshift describes formal H-count changes between the drawings. An incomplete
    enumeration can change the choice of representative.
    """

    source_block: str
    parent: str
    canonical: str
    achiral: str
    parent_key: str
    canonical_key: str
    scaffold: str
    generic: str
    n5: bool
    n6: bool
    hshift: str
    enumeration_status: str = "Unknown"
    tautomer_count: int | None = None

    @property
    def same_key(self) -> bool:
        """Whether the two full standard InChIKeys match."""
        return bool(self.parent_key) and self.parent_key == self.canonical_key

    @property
    def same_block(self) -> bool:
        """Whether the two standard InChIKey connectivity blocks match."""
        return bool(self.parent_key) and self.parent_key[:14] == self.canonical_key[:14]


def _parse(smiles: str) -> Chem.Mol:
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Expected a non-empty SMILES string")
    smiles = smiles.strip()
    # BindingDB records include CXSMILES stereo annotations. Retain the block
    # while rejecting ignored names, additional records and embedded NULs.
    if "\x00" in smiles or not re.fullmatch(r"[^\s|]+(?:[ \t]+\|[^|\r\n]*\|)?", smiles):
        raise ValueError("Supply a single SMILES or CXSMILES without a trailing name")
    options = Chem.SmilesParserParams()
    options.parseName = False
    options.allowCXSMILES = True
    options.strictCXSMILES = True
    try:
        mol = Chem.MolFromSmiles(smiles, options)
    except (RuntimeError, TypeError, OverflowError, ValueError) as exc:
        raise ValueError("Invalid SMILES") from exc
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid SMILES")
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            raise ValueError("Wildcard atoms cannot identify a registered compound")
        atom.SetAtomMapNum(0)
    return mol


def _key(mol: Chem.Mol) -> str:
    key = Chem.MolToInchiKey(mol)
    if not key or len(key) != 27:
        raise ValueError("Could not assign a standard InChIKey")
    return key


def fingerprint(smiles: str) -> DataStructs.ExplicitBitVect:
    """Return a new 2048-bit, radius-two Morgan fingerprint of this drawing.

    This operation preserves the specified tautomer and strips stereochemistry.
    Use prepare first when converting a raw input to the two study drawings.
    """
    mol = _parse(smiles)
    Chem.RemoveStereochemistry(mol)
    return _ECFP4.GetFingerprint(mol)


def _hydrogen_shift(p: Chem.Mol, c: Chem.Mol, achiral: str) -> str:
    if Chem.MolToSmiles(p) == achiral:
        return "unchanged"

    def skeleton(mol: Chem.Mol):
        atoms = [(atom.GetAtomicNum(), atom.GetIsotope()) for atom in mol.GetAtoms()]
        edges = {
            tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
            for b in mol.GetBonds()
        }
        return atoms, edges

    # The enumerator keeps atom indices. Compare atoms before any SMILES round trip.
    if skeleton(p) != skeleton(c):
        raise ValueError("The two drawings do not preserve indexed heavy-atom connectivity")
    changes = []
    for a, b in zip(p.GetAtoms(), c.GetAtoms()):
        delta = b.GetTotalNumHs() - a.GetTotalNumHs()
        if delta:
            changes.append((delta, a.GetSymbol(), a.GetIsAromatic() and b.GetIsAromatic()))
    if not changes:
        return "no_net_H"
    if sorted(item[0] for item in changes) != [-1, 1]:
        return "multiple"
    pair = "-".join(sorted(item[1] for item in changes))
    if pair == "N-N" and all(item[2] for item in changes):
        return "aromatic_N-N"
    return pair


def _prepare(source: Chem.Mol) -> Prepared:
    source_block = _key(source)[:14]
    p = std.Cleanup(source)
    p = std.DisconnectOrganometallics(p)
    p = std.FragmentParent(p)
    p = std.Uncharger().uncharge(p)
    if p is None or not p.GetNumAtoms():
        raise ValueError("Structure preparation yielded an empty parent")

    enumerator = std.TautomerEnumerator()
    enumerator.SetMaxTautomers(16)
    enumerator.SetMaxTransforms(1000)
    result = enumerator.Enumerate(p)
    if not len(result):
        raise ValueError("No valid tautomer generated")
    # Use the same canonicalisation entry point as the original study.
    # A separate enumeration exposes the stop reason and observed count.
    c = enumerator.Canonicalize(p)
    Chem.SanitizeMol(p)
    Chem.SanitizeMol(c)
    if (
        rdMolDescriptors.CalcMolFormula(p) != rdMolDescriptors.CalcMolFormula(c)
        or Chem.GetFormalCharge(p) != Chem.GetFormalCharge(c)
    ):
        raise ValueError("The two drawings differ in molecular formula or formal charge")
    parent, canonical = Chem.MolToSmiles(p), Chem.MolToSmiles(c)
    parent_key, canonical_key = _key(p), _key(c)
    Chem.RemoveStereochemistry(p)
    Chem.RemoveStereochemistry(c)
    achiral = Chem.MolToSmiles(c)
    hshift = _hydrogen_shift(p, c, achiral)
    core = MurckoScaffold.GetScaffoldForMol(c)
    if core.GetNumAtoms():
        scaffold = Chem.MolToSmiles(core)
        generic = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core))
    else:
        scaffold = generic = "ACYCLIC"
    n_ring_sizes = {
        len(ring)
        for ring in c.GetRingInfo().AtomRings()
        if any(c.GetAtomWithIdx(i).GetAtomicNum() == 7 for i in ring)
    }
    return Prepared(
        source_block=source_block,
        parent=parent,
        canonical=canonical,
        achiral=achiral,
        parent_key=parent_key,
        canonical_key=canonical_key,
        scaffold=scaffold,
        generic=generic,
        n5=5 in n_ring_sizes,
        n6=6 in n_ring_sizes,
        hshift=hshift,
        enumeration_status=str(result.status),
        tautomer_count=len(result),
    )


def prepare(smiles: str) -> Prepared:
    """Prepare a SMILES (including CXSMILES) with the R13 RDKit protocol.

    Cleanup, metal disconnection, fragment parent selection and uncharging
    precede canonical tautomer selection (16 structures, 1000 transforms).
    Inspect enumeration_status for truncation. The result is a representation
    for comparing searches and does not establish a solution-state population.
    Raises ValueError for invalid or unsupported inputs.
    """
    source = _parse(smiles)
    try:
        return _prepare(source)
    except (RuntimeError, TypeError, IndexError, OverflowError, AttributeError) as exc:
        raise ValueError(f"RDKit could not prepare this structure ({exc})") from exc
