"""Build the fixed inputs before measuring or comparing query preprocessing."""
import csv
import hashlib

import numpy as np
from rdkit import Chem

import lib_core as chem


def read_queries(data):
    with (data/'subset_membership.csv').open(encoding='utf-8') as f:
        positions = {int(r['dedup_idx']): int(r['lib_pos']) for r in csv.DictReader(f) if int(r['is_query'])}
    inputs = {}
    te = chem.new_tautomer_enumerator()
    with (data/'lib_moses.csv').open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            source = int(row['idx'])
            if source not in positions:
                continue
            std = row['std_smiles']
            seed = int(hashlib.md5(std.encode()).hexdigest()[:8], 16)
            value = chem.variant_tautomer(Chem.MolFromSmiles(std), te, seed)
            if value is not None:
                inputs[positions[source]] = value
    return dict(sorted(inputs.items()))


def direct(smiles, scheme):
    molecule = chem.standardize_mol(Chem.MolFromSmiles(smiles))
    return np.packbits(chem.fp_bits(molecule, scheme))


def expanded(smiles, scheme, te, cap):
    family = chem.family_smiles(Chem.MolFromSmiles(smiles), te=te, cap=16)
    fps = [chem.fp_bits(Chem.MolFromSmiles(s), scheme) for s in family[:cap]]
    if not fps or any(x is None for x in fps):
        raise ValueError(f'Unable to fingerprint query {smiles}')
    return np.packbits(np.bitwise_or.reduce(fps, axis=0)), len(family)
