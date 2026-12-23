"""Compare query and index treatments on the standardised index."""
from __future__ import annotations

import csv
import gc
import os
import sys
import time
from pathlib import Path
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from rdkit import RDLogger

import lib_core as L
import pooling as P
import retrieval as R
from query_inputs import read_queries, expanded

RDLogger.DisableLog('rdApp.*')
TOPK = 10
KS = [3, 5, 8]
METHODS = ['random_member', 'union', 'majority', 'medoid']
NPROC = 24


def _expand_chunk(args):
    scheme, cap, chunk = args
    te = L.new_tautomer_enumerator()
    return [(pos, expanded(raw, scheme, te, cap)[0]) for pos, raw in chunk]


def build_query_expansion(scheme, dim, inputs, cap, size):
    positions = list(inputs.items())
    chunks = [positions[i:i + 100] for i in range(0, len(positions), 100)]
    out = np.zeros((size, (dim + 7) // 8), dtype=np.uint8)
    with Pool(min(6, len(chunks))) as pool:
        for part in pool.imap(_expand_chunk, [(scheme, cap, chunk) for chunk in chunks]):
            for pos, packed in part:
                out[pos] = packed
    return out


def main():
    schemes = sys.argv[1].split(',') if len(sys.argv) > 1 else ['ecfp4', 'maccs', 'ecfp6']
    t0 = time.time()
    scaffold_ids = np.load(os.path.join(ROOT, 'data', 'scaffold_ids.npy'))
    N = len(scaffold_ids)
    true_idx = np.arange(N, dtype=np.int64)
    inputs = read_queries(Path(ROOT)/'data')
    (Path(ROOT)/'results').mkdir(exist_ok=True)
    rows, store = [], {}
    for scheme in schemes:
        ts = time.time()
        d = np.load(os.path.join(ROOT, 'data', 'fp', scheme + '.npz'))
        dim = int(d['dim'][0])
        lib_std = R.unpack(d['lib_std'], dim)
        fam, n_fam = d['fam'], d['n_fam']
        isq = d['is_query'].astype(np.uint8)
        Qraw = R.unpack(d['q_raw_tautomer'], dim)
        Qstd = R.unpack(d['q_std_tautomer'], dim)
        vq = (d['mask_q_raw_tautomer'].astype(np.uint8) * isq).astype(np.uint8)

        if not np.array_equal(list(inputs), np.flatnonzero(vq)):
            raise ValueError('Query input IDs and fingerprint matrix disagree.')

        def run(name, Lf, QQ, K, note=''):
            res = R.run_retrieval(QQ, Lf, true_idx, vq, topk=TOPK,
                                  scaffold_lib=scaffold_ids, scaffold_q=scaffold_ids)
            s = R.summarize(res)
            row = dict(scheme=scheme, method=name, K=K, note=note, **s)
            rows.append(row)
            store['%s|%s|%d' % (scheme, name, K)] = {
                'qidx': res['qidx'], 'rank_inclusive': res['rank_inclusive'],
                'rank_exclusive': res['rank_exclusive'], 'sim_true': res['sim_true'],
                'best_other': res['best_other']}
            print('  %-24s K=%d n=%d r1=%.4f (excl %.4f) r10=%.4f scaff_r10=%.4f '
                  'p10=%.4f' % (name, K, s['n'], s['recall@1'], s['recall@1_excl'],
                                s['recall@10'], s.get('scaffold_r10', float('nan')),
                                s.get('scaffold_p10', float('nan'))), flush=True)
            return s

        run('raw_query', lib_std, Qraw, 1, 'no query pre-processing (= configuration B)')
        run('query_standardized', lib_std, Qstd, 1, 'standardise the query with the index rule')
        for K in KS:
            for meth in METHODS:
                Lp = P.build_pooled(fam, dim, K, n_fam, meth)
                run(meth, Lp, Qraw, K, 'index-side pooling')
                del Lp
                gc.collect()
            Qexp = build_query_expansion(scheme, dim, inputs, K, N)
            Qexp_f = R.unpack(Qexp, dim)
            run('query_expansion_input', lib_std, Qexp_f, K, 'expand the query from its own input')
            del Qexp_f
            np.save(os.path.join(ROOT, 'results', 'qexp_%s_K%d.npy' % (scheme, K)), Qexp)
            del Qexp
        # oracle upper bound: pool the index record's family (not deployable)
        for K in [3]:
            Lp = P.build_pooled(fam, dim, K, n_fam, 'union')
            run('oracle_expansion', lib_std, Lp, K, 'ORACLE: uses the index record family')
            del Lp
        del lib_std, Qraw, Qstd, d
        gc.collect()
        print('%-8s done %.0fs' % (scheme, time.time() - ts), flush=True)

    out = os.path.join(ROOT, 'results', 'study2_mitigation.csv')
    keys = sorted({k for r in rows for k in r})
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    np.savez_compressed(os.path.join(ROOT, 'results', 'study2_per_query.npz'), **store)
    print('saved', out, 'rows', len(rows), 'total %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
