"""Compare representation edits on the same query subset for the alternative index."""
from __future__ import annotations

import csv
import gc
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import lib_core as L
import retrieval as R

KINDS = L.VARIANT_KINDS
TOPK = 10


def alt_tautomer_library(fam_packed, dim, n_fam, seed=11, chunk=8000):
    N, Kmax, _ = fam_packed.shape
    nb = (dim + 7) // 8
    out = np.zeros((N, dim), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        n = e - s
        fc = R.unpack(fam_packed[s:e].reshape(-1, nb), dim).reshape(n, Kmax, dim)
        k_eff = np.clip(n_fam[s:e], 1, Kmax).astype(np.int64)
        idx = np.array([rng.integers(1, k) if k > 1 else 0 for k in k_eff], dtype=np.int64)
        out[s:e] = fc[np.arange(n), idx, :]
    return out


def main():
    schemes = sys.argv[1].split(',') if len(sys.argv) > 1 else L.FP_NAMES
    t0 = time.time()
    scaffold_ids = np.load(os.path.join(ROOT, 'data', 'scaffold_ids.npy'))
    N = len(scaffold_ids)
    true_idx = np.arange(N, dtype=np.int64)
    rows = []
    store = {}
    for scheme in schemes:
        ts = time.time()
        d = np.load(os.path.join(ROOT, 'data', 'fp', scheme + '.npz'))
        dim = int(d['dim'][0])
        isq = d['is_query'].astype(np.uint8)
        lib_raw = R.unpack(d['lib_raw'], dim)
        lib_std = R.unpack(d['lib_std'], dim)
        n_fam = d['n_fam']
        fam = d['fam'] if 'fam' in d else None

        base = R.run_retrieval(lib_std, lib_std, true_idx, isq, topk=TOPK,
                               scaffold_lib=scaffold_ids, scaffold_q=scaffold_ids)
        s = R.summarize(base)
        rows.append(dict(scheme=scheme, config='baseline_identity', kind='none', **s))
        base_map = {int(p): set(int(x) for x in t if x >= 0)
                    for p, t in zip(base['qidx'], base['top_idx'])}
        print('%-8s baseline r1=%.4f scaff_r10=%.4f (n=%d)' % (
            scheme, s['recall@1'], s.get('scaffold_r10', float('nan')), s['n']), flush=True)

        def run(cname, kind, Q, Lf, valid):
            v = (valid.astype(np.uint8) * isq).astype(np.uint8)
            res = R.run_retrieval(Q, Lf, true_idx, v, topk=TOPK,
                                  scaffold_lib=scaffold_ids, scaffold_q=scaffold_ids)
            s = R.summarize(res)
            jac, repl, inter = R.overlap_stats(base_map, res['qidx'], res['top_idx'])
            row = dict(scheme=scheme, config=cname, kind=kind, jaccard=jac,
                       replaced=repl, shared=inter, **s)
            rows.append(row)
            store['%s|%s|%s' % (scheme, cname, kind)] = {
                'qidx': res['qidx'], 'rank_inclusive': res['rank_inclusive'],
                'rank_exclusive': res['rank_exclusive'], 'sim_true': res['sim_true'],
                'n_equal': res['n_equal']}
            print('  %-16s %-9s n=%4d r1=%.3f (excl %.3f) r10=%.3f self=%.3f '
                  'jac=%.3f repl=%.2f' % (cname, kind, s['n'], s['recall@1'],
                                          s['recall@1_excl'], s['recall@10'],
                                          s['mean_self_sim'], jac, repl), flush=True)
            return res

        for kind in KINDS:
            Qraw = R.unpack(d['q_raw_' + kind], dim)
            Qstd = R.unpack(d['q_std_' + kind], dim)
            vraw = d['mask_q_raw_' + kind]
            vstd = d['mask_q_std_' + kind]
            if vraw.sum() < 20:
                del Qraw, Qstd
                continue
            run('A_raw_raw', kind, Qraw, lib_raw, vraw)
            run('B_std_lib_rawq', kind, Qraw, lib_std, vraw)
            run('C_std_std', kind, Qstd, lib_std, vstd)
            del Qraw, Qstd
        if d['mask_q_lex'].sum() >= 20:
            Q = R.unpack(d['q_lex'], dim)
            run('D_std_lexq', 'tautomer', Q, lib_std, d['mask_q_lex'])
            del Q

        # E: simulated alternative-tautomer index, restricted to the same tautomer-query subset as A-D
        if fam is not None:
            lib_alt = alt_tautomer_library(fam, dim, n_fam)
            common = d['mask_q_raw_tautomer']
            run('E_altlib_taut', 'tautomer', lib_std.copy(), lib_alt, common)
            del lib_alt

        del lib_raw, lib_std, d
        gc.collect()
        print('%-8s done %.0fs' % (scheme, time.time() - ts), flush=True)

    out = os.path.join(ROOT, 'results', 'study1_audit.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    np.savez_compressed(os.path.join(ROOT, 'results', 'study1_per_query.npz'), **store)
    print('saved', out, 'rows', len(rows), 'total %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
