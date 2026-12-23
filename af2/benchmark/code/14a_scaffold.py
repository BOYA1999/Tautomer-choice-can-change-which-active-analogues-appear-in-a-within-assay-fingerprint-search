"""Compute Bemis-Murcko scaffolds for the 100k study library (conventional
analogue-retrieval reference task) and per-structure chemistry descriptors.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')

NPROC = 28
CHUNK = 1000

# functional-group probes used to interpret fragility
SMARTS = {
    'carboxylic_acid': '[CX3](=O)[OX2H1]',
    'amide': '[NX3][CX3](=[OX1])',
    'sulfonamide': '[SX4](=O)(=O)[NX3]',
    'ketone': '[#6][CX3](=[OX1])[#6]',
    'phenol': '[OX2H1]c',
    'heteroaromatic_NH': '[nH]',
    'pyridine_N': '[nX2;H0]',
    'primary_amine': '[NX3;H2][CX4,c]',
    'aniline': '[NX3;H1,H2]c',
    'nitro': '[NX3](=O)=O',
    'aliphatic_ring': '[R;!a]',
    'stereocentre': '[C@H,C@@H]',
}


def _worker(chunk):
    patts = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
    out = []
    for pos, std in chunk:
        try:
            m = Chem.MolFromSmiles(std)
            if m is None:
                out.append((pos, '', {}))
                continue
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
            flags = {k: int(bool(m.HasSubstructMatch(p))) for k, p in patts.items() if p is not None}
            out.append((pos, scaf, flags))
        except Exception:
            out.append((pos, '', {}))
    return out


def main():
    t0 = time.time()
    lib = {}
    with open(os.path.join(ROOT, 'data', 'lib_moses.csv'), encoding='utf-8') as f:
        for row in csv.DictReader(f):
            lib[int(row['idx'])] = row['std_smiles']
    mem = []
    with open(os.path.join(ROOT, 'data', 'subset_membership.csv'), encoding='utf-8') as f:
        for row in csv.DictReader(f):
            mem.append((int(row['lib_pos']), int(row['dedup_idx'])))
    mem.sort()
    rows = [(pos, lib[s]) for pos, s in mem]
    chunks = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
    res = []
    with Pool(NPROC) as pool:
        for k, r in enumerate(pool.imap(_worker, chunks)):
            res.extend(r)
            if k % 10 == 0:
                print('chunk %d/%d %.0fs' % (k, len(chunks), time.time() - t0), flush=True)
    res.sort()
    scaffolds = [r[1] for r in res]
    uniq = {s: i for i, s in enumerate(sorted(set(scaffolds)))}
    ids = np.array([uniq[s] for s in scaffolds], dtype=np.int32)
    np.save(os.path.join(ROOT, 'data', 'scaffold_ids.npy'), ids)
    with open(os.path.join(ROOT, 'data', 'scaffolds.json'), 'w') as f:
        json.dump({'n_unique': len(uniq), 'n_total': len(scaffolds),
                   'n_empty': int(sum(1 for s in scaffolds if s == ''))}, f, indent=2)
    keys = list(SMARTS.keys())
    mat = np.zeros((len(res), len(keys)), dtype=np.uint8)
    for i, r in enumerate(res):
        for j, k in enumerate(keys):
            mat[i, j] = r[2].get(k, 0)
    np.save(os.path.join(ROOT, 'data', 'fg_flags.npy'), mat)
    with open(os.path.join(ROOT, 'data', 'fg_keys.json'), 'w') as f:
        json.dump(keys, f)
    print('unique scaffolds', len(uniq), 'empty', sum(1 for s in scaffolds if s == ''),
          'time %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
