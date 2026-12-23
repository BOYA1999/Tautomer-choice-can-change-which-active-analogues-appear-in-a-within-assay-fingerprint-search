"""Pass 1: build the standardised, de-duplicated study library from MOSES/ZINC.

Outputs
-------
data/lib_moses.csv       : idx, moses_row_0based, raw_smiles, std_smiles, heavy, rings, stereo, mw
data/lib_moses_stats.json: filtering / dedup counts
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

import lib_core as L

RDLogger.DisableLog('rdApp.*')

NPROC = 28
CHUNK = 4000


def heavy_ok(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return m.GetNumHeavyAtoms()


def _worker(chunk):
    """chunk: list of (row_id, smiles) -> list of records."""
    out = []
    for rid, smi in chunk:
        try:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                out.append((rid, smi, None, 'unparsable'))
                continue
            if any(a.GetSymbol() in ('Fe', 'Cu', 'Zn', 'Mg', 'Mn', 'Co', 'Ni', 'Pd', 'Pt')
                   for a in m.GetAtoms()):
                out.append((rid, smi, None, 'metal'))
                continue
            if m.GetNumHeavyAtoms() < 10 or m.GetNumHeavyAtoms() > 60:
                out.append((rid, smi, None, 'size'))
                continue
            std = L.standardize_mol(m)
            if std is None or std.GetNumHeavyAtoms() < 8:
                out.append((rid, smi, None, 'standardization'))
                continue
            if len(Chem.GetMolFrags(std)) != 1:
                out.append((rid, smi, None, 'multicomponent'))
                continue
            s = Chem.MolToSmiles(std)
            stereo = any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in std.GetAtoms()) or \
                any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in std.GetBonds())
            out.append((rid, smi, s, 'ok',
                        std.GetNumHeavyAtoms(),
                        rdMolDescriptors.CalcNumRings(std),
                        int(stereo),
                        round(Descriptors.MolWt(std), 2)))
        except Exception as e:  # pragma: no cover
            out.append((rid, smi, None, 'exception:' + type(e).__name__))
    return out


def main():
    src = os.path.join(ROOT, 'data', 'moses_dataset_v1.csv')
    t0 = time.time()
    rows = []
    with open(src, encoding='utf-8') as f:
        r = csv.reader(f)
        header = next(r)
        for i, row in enumerate(r):
            rows.append((i, row[0]))
    print('rows read', len(rows), 'header', header, flush=True)

    recs = []
    with Pool(NPROC) as pool:
        chunks = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
        for k, res in enumerate(pool.imap(_worker, chunks)):
            recs.extend(res)
            if k % 20 == 0:
                print('chunk %d/%d  %.0fs' % (k, len(chunks), time.time() - t0), flush=True)

    stats = {'input_rows': len(rows)}
    reasons = {}
    ok = []
    for rec in recs:
        if rec[2] is None:
            reasons[rec[3]] = reasons.get(rec[3], 0) + 1
        else:
            ok.append(rec)
    stats['rejected_by_reason'] = reasons
    stats['valid_records'] = len(ok)

    # de-duplicate on the standardised canonical SMILES, keeping the first raw form
    seen = set()
    uniq = []
    for rec in ok:
        rid, raw, std, flag, heavy, rings, stereo, mw = rec
        if std in seen:
            continue
        seen.add(std)
        uniq.append((rid, raw, std, heavy, rings, stereo, mw))
    stats['unique_structures'] = len(uniq)
    stats['duplicate_fraction'] = round(1 - len(uniq) / max(len(ok), 1), 4)

    out_csv = os.path.join(ROOT, 'data', 'lib_moses.csv')
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['idx', 'moses_row_0based', 'raw_smiles', 'std_smiles', 'heavy', 'rings', 'stereo', 'mw'])
        for i, rec in enumerate(uniq):
            w.writerow([i, *rec])
    stats['seconds'] = round(time.time() - t0, 1)
    with open(os.path.join(ROOT, 'data', 'lib_moses_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == '__main__':
    main()
