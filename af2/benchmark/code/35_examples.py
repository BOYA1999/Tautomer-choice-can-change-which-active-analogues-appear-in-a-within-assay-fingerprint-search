"""The fifteen lowest ECFP4 target similarities for tautomer inputs in configuration B."""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from rdkit import Chem, RDLogger

import lib_core as L

RDLogger.DisableLog('rdApp.*')


def main():
    pq = np.load(os.path.join(ROOT, 'results', 'study1_per_query.npz'), allow_pickle=True)
    rec = pq['ecfp4|B_std_lib_rawq|tautomer'].item()
    qidx, sims = rec['qidx'], rec['sim_true']
    d = np.load(os.path.join(ROOT, 'data', 'fp', 'ecfp4.npz'))
    n_fam = d['n_fam']

    lib = {}
    with open(os.path.join(ROOT, 'data', 'lib_moses.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            lib[int(r['idx'])] = r['std_smiles']
    mem = []
    with open(os.path.join(ROOT, 'data', 'subset_membership.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            mem.append((int(r['lib_pos']), int(r['dedup_idx'])))
    mem.sort()
    std_by_pos = [lib[s] for _, s in mem]

    te = L.new_tautomer_enumerator()
    order = np.argsort(sims)
    out = []
    for j in order:
        pos = int(qidx[j])
        std = std_by_pos[pos]
        m = Chem.MolFromSmiles(std)
        if m is None:
            continue
        var = L.make_variants(m, te, seed_key=std)['tautomer']
        if not var:
            continue
        out.append({'library_pos': pos, 'stored_form': std, 'query_form': var,
                    'tautomer_family_size': int(n_fam[pos]),
                    'ecfp4_self_similarity': round(float(sims[j]), 3),
                    'rank_inclusive': int(rec['rank_inclusive'][j]),
                    'rank_exclusive': int(rec['rank_exclusive'][j])})
        if len(out) >= 15:
            break

    path = os.path.join(ROOT, 'results', 'failure_examples.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        for r in out:
            w.writerow(r)
    print('wrote', path, len(out), 'examples')
    for r in out[:4]:
        print('%-8.3f family=%d  %s  ->  %s' % (r['ecfp4_self_similarity'],
                                                r['tautomer_family_size'],
                                                r['stored_form'][:60], r['query_form'][:60]))


if __name__ == '__main__':
    main()
