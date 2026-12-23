"""Cross-database prevalence check on ChEMBL 37 chemical representations.

Reports, for the sampled ChEMBL structure records: multi-component (salt) records,
charged records, stereo-annotated records, and the distribution of tautomer
family sizes after standardisation.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from rdkit import Chem, RDLogger

import lib_core as L

RDLogger.DisableLog('rdApp.*')

NPROC = 20
CHUNK = 2000
SAMPLE = 300_000


def _worker(chunk):
    te = L.new_tautomer_enumerator()
    out = []
    for cid, smi in chunk:
        try:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                out.append((0, 0, 0, 0))
                continue
            nfrag = len(Chem.GetMolFrags(m))
            charged = int(any(a.GetFormalCharge() != 0 for a in m.GetAtoms()))
            stereo = int(any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in m.GetAtoms()))
            std = L.standardize_mol(m)
            if std is None:
                out.append((1, 1, 0, 0))
                continue
            fam = L.family_smiles(std, te=te, cap=8)
            out.append((nfrag > 1, charged, stereo, min(len(fam), 8)))
        except Exception:
            out.append((0, 0, 0, 0))
    return out


def main():
    path = os.path.join(ROOT, 'data', 'chembl_37_chemreps.txt.gz')
    t0 = time.time()
    rows = []
    with gzip.open(path, 'rt', encoding='utf-8', errors='ignore') as f:
        header = f.readline().rstrip('\n').split('\t')
        i_id = header.index('chembl_id') if 'chembl_id' in header else 0
        i_smi = header.index('canonical_smiles') if 'canonical_smiles' in header else 1
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if len(parts) <= max(i_id, i_smi):
                continue
            if not parts[i_smi]:
                continue
            rows.append((parts[i_id], parts[i_smi]))
    print('chembl rows', len(rows), 'header', header[:5], flush=True)
    import random
    if len(rows) > SAMPLE:
        rng = random.Random(2024)
        rows = rng.sample(rows, SAMPLE)
        print('sampled', len(rows), flush=True)
    chunks = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
    res = []
    with Pool(NPROC) as pool:
        for k, r in enumerate(pool.imap(_worker, chunks)):
            res.extend(r)
            if k % 50 == 0:
                print('chunk %d/%d %.0fs' % (k, len(chunks), time.time() - t0), flush=True)
    n = len(res)
    salt = sum(1 for r in res if r[0])
    charged = sum(1 for r in res if r[1])
    stereo = sum(1 for r in res if r[2])
    fam1 = sum(1 for r in res if r[3] <= 1)
    fam = Counter(r[3] for r in res)
    out = {
        'n_records': n,
        'pct_multicomponent': round(100 * salt / n, 2),
        'pct_charged': round(100 * charged / n, 2),
        'pct_stereo': round(100 * stereo / n, 2),
        'pct_single_tautomer': round(100 * fam1 / n, 2),
        'pct_multi_tautomer': round(100 * (n - fam1) / n, 2),
        'family_size_counts': {str(k): v for k, v in sorted(fam.items())},
        'seconds': round(time.time() - t0, 1),
    }
    with open(os.path.join(ROOT, 'results', 'chembl_prevalence.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main()
