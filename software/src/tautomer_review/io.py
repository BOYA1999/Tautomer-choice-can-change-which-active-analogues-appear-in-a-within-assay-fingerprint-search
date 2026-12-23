"""Local readers for one assay library. Invalid inputs fail visibly."""
from __future__ import annotations

import csv
from importlib.resources import files
from pathlib import Path
from rdkit import Chem

from .core import Compound, ReviewIndex


def _rows(stream, delim):
    reader = csv.DictReader(stream, delimiter=delim, strict=True)
    headers = reader.fieldnames or []
    names = [h.strip().lower() for h in headers]
    if not {'id', 'smiles'} <= set(names):
        raise ValueError("Required columns: id,smiles. Optional concentration column: nm")
    if len(set(names)) != len(names) or '' in names:
        raise ValueError("Empty or repeated header")
    reader.fieldnames = names
    for other in ('activity', 'potency', 'ic50', 'ki', 'ec50', 'value', 'um'):
        if other in names and 'nm' not in names:
            raise ValueError("Convert concentrations to nM and label the column nm or omit it")
    for r in reader:
        if None in r or None in r.values():
            raise ValueError(f"Wrong number of columns near line {reader.line_num}")
        yield {k: v.strip() for k, v in r.items()}


def _sdf(path):
    with path.open('rb') as f:
        for i, mol in enumerate(Chem.ForwardSDMolSupplier(f), 1):
            if mol is None:
                raise ValueError(f"Invalid SDF record {i}")
            names = list(mol.GetPropNames())
            if len(set(k.lower() for k in names)) != len(names):
                raise ValueError(f"Ambiguous SDF properties at record {i}")
            props = {k.lower(): mol.GetProp(k).strip() for k in names}
            if 'id' not in props:
                props['id'] = mol.GetProp('_Name').strip() if mol.HasProp('_Name') else ''
            props['smiles'] = Chem.MolToSmiles(mol)
            yield props


def _read(rows):
    common = set()
    out = []
    for n, r in enumerate(rows, 1):
        if not r['id'] or not r['smiles']:
            raise ValueError(f"Missing ID or structure at record {n}")
        if r.get('unit', '').lower() not in ('', 'nm') or r.get('units', '').lower() not in ('', 'nm'):
            raise ValueError(f"Expected concentrations in nM at record {n}")
        common.add(tuple(r.get(key, '') for key in ('assay', 'assay_id', 'endpoint')))
        if len(common) > 1:
            raise ValueError("Split input by assay and endpoint before indexing")
        out.append(Compound(r['id'], r['smiles'], r.get('nm') or None))
    if not out:
        raise ValueError("No registration rows")
    return out


def read_compounds(path: str | Path) -> list[Compound]:
    """Read UTF-8 CSV/TSV (id,smiles,nm) or SDF (id or title, optional nm)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in ('.sdf', '.sd'):
        return _read(_sdf(path))
    if ext not in ('.csv', '.tsv'):
        raise ValueError("Expected a .csv, .tsv or .sdf library")
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        return _read(_rows(stream, '\t' if ext == '.tsv' else ','))


def demo_index() -> ReviewIndex:
    """Small illustrative library with fictional concentrations. Query ID is Q."""
    with files(__package__).joinpath('demo.csv').open('r', encoding='utf-8', newline='') as stream:
        return ReviewIndex(_read(_rows(stream, ',')))


def demo() -> dict:
    """Return an annotated example result using entirely fictional concentrations."""
    r = demo_index().review("Q")
    r['demo'] = True
    r['warnings'].insert(0, "Illustrative data only. All concentrations are fictional.")
    return r

