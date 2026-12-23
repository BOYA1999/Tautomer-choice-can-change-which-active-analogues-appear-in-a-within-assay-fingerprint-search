"""Pass 3 (v2): fingerprint matrices for the library and for every equivalent
representation of the study subset.  Families are enumerated once per molecule
and reused across all fingerprint schemes.

Stored keys (bit-packed, 1 bit per position) per scheme npz:
  lib_raw, lib_std
  q_raw_<kind>, q_std_<kind>  with mask_q_<...>
  q_lex                        alternative canonical-tautomer rule
  fam, n_fam                   tautomer family fingerprints (canonical first)
"""
from __future__ import annotations

import csv
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from rdkit import Chem, RDLogger

import lib_core as L

RDLogger.DisableLog('rdApp.*')

NPROC = 28
CHUNK = 400
FAM_CAP = 8
KINDS = L.VARIANT_KINDS
SCHEMES = L.FP_NAMES


def pack(fp):
    return np.packbits(fp.astype(bool))


def _worker(chunk):
    te = L.new_tautomer_enumerator()
    res = defaultdict(list)
    schemes = SCHEMES
    for pos, raw, std in chunk:
        m_std = Chem.MolFromSmiles(std)
        m_raw = Chem.MolFromSmiles(raw)
        fam = L.family_smiles(m_std, te=te, cap=FAM_CAP) if m_std is not None else []
        fam = [f for f in fam if f]
        fam_mols = [Chem.MolFromSmiles(f) for f in fam]
        var = L.make_variants(m_std, te, seed_key=std) if m_std is not None else {}
        vtaut = var.get('tautomer')
        lex_smi = None
        if vtaut:
            famq = [f for f in (L.family_smiles(Chem.MolFromSmiles(vtaut), te=te, cap=FAM_CAP) or []) if f]
            if famq:
                lex_smi = min(famq)
        res['n_fam'].append(len(fam))
        res['lex_smi'].append(lex_smi or '')
        for scheme in SCHEMES:
            dim = L.fp_dim(scheme)
            def P(mol):
                if mol is None:
                    return None
                f = L.fp_bits(mol, scheme)
                return None if f is None else pack(f)
            res[scheme + '|lib_raw'].append(P(m_raw))
            res[scheme + '|lib_std'].append(P(m_std))
            for j in range(FAM_CAP):
                res[scheme + '|fam'].append(P(fam_mols[j]) if j < len(fam_mols) else None)
            for kind in KINDS:
                v = var.get(kind)
                if v is None:
                    res[scheme + '|q_raw_' + kind].append(None)
                    res[scheme + '|q_std_' + kind].append(None)
                    continue
                mv = Chem.MolFromSmiles(v)
                res[scheme + '|q_raw_' + kind].append(P(mv))
                res[scheme + '|q_std_' + kind].append(P(L.standardize_mol(mv)))
            res[scheme + '|q_lex'].append(P(Chem.MolFromSmiles(lex_smi)) if lex_smi else None)
    return dict(res)


def stack(items, dim_bits):
    nb = (dim_bits + 7) // 8
    n = len(items)
    out = np.zeros((n, nb), dtype=np.uint8)
    mask = np.zeros(n, dtype=np.uint8)
    for i, it in enumerate(items):
        if it is None or it.shape[0] != nb:
            continue
        out[i] = it
        mask[i] = 1
    return out, mask


def main():
    global SCHEMES
    if len(sys.argv) > 1:
        SCHEMES = sys.argv[1].split(',')
    t0 = time.time()
    lib = {}
    with open(os.path.join(ROOT, 'data', 'lib_moses.csv'), encoding='utf-8') as f:
        for row in csv.DictReader(f):
            lib[int(row['idx'])] = (row['raw_smiles'], row['std_smiles'], int(row['heavy']),
                                    int(row['rings']), int(row['stereo']), float(row['mw']))
    mem = []
    with open(os.path.join(ROOT, 'data', 'subset_membership.csv'), encoding='utf-8') as f:
        for row in csv.DictReader(f):
            mem.append((int(row['lib_pos']), int(row['dedup_idx']), int(row['is_query'])))
    mem.sort()
    rows = [(pos, lib[s][0], lib[s][1]) for pos, s, _ in mem]
    print('subset rows', len(rows), flush=True)
    os.makedirs(os.path.join(ROOT, 'data', 'fp'), exist_ok=True)
    chunks = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
    acc = defaultdict(list)
    with Pool(NPROC) as pool:
        for k, res in enumerate(pool.imap(_worker, chunks)):
            for key, vals in res.items():
                acc[key].extend(vals)
            if k % 10 == 0:
                print('chunk %d/%d %.0fs' % (k, len(chunks), time.time() - t0), flush=True)

    meta = {
        'heavy': np.array([lib[s][2] for _, s, _ in mem], dtype=np.int16),
        'rings': np.array([lib[s][3] for _, s, _ in mem], dtype=np.int16),
        'stereo': np.array([lib[s][4] for _, s, _ in mem], dtype=np.uint8),
        'mw': np.array([lib[s][5] for _, s, _ in mem], dtype=np.float32),
        'is_query': np.array([q for _, _, q in mem], dtype=np.uint8),
        'n_fam': np.array(acc['n_fam'], dtype=np.uint8),
        'lex_smi': np.array(acc['lex_smi']),
    }
    for scheme in SCHEMES:
        dim = L.fp_dim(scheme)
        out = {}
        for key in list(acc.keys()):
            if not key.startswith(scheme + '|'):
                continue
            name = key.split('|', 1)[1]
            arr, mask = stack(acc[key], dim)
            if name == 'fam':
                out['fam'] = arr.reshape(len(rows), FAM_CAP, (dim + 7) // 8)
            else:
                out[name] = arr
                out['mask_' + name] = mask
        for k, v in meta.items():
            out[k] = v
        out['dim'] = np.array([dim])
        np.savez_compressed(os.path.join(ROOT, 'data', 'fp', scheme + '.npz'), **out)
        print('saved %s' % scheme, flush=True)
    print('ALL DONE %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
