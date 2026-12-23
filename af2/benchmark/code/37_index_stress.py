"""Paired post hoc comparison on the simulated alternative-tautomer index."""
import csv
import json
from pathlib import Path

import numba
import numpy as np
from rank_exact import rank_bounds, words_and_counts

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT/'results'


def main():
    numba.set_num_threads(min(8, numba.get_num_threads()))
    records, summaries = [], []
    with np.load(RES/'study1_per_query.npz', allow_pickle=True) as audit, np.load(RES/'study2_per_query.npz', allow_pickle=True) as mitigation:
        for scheme in ('ecfp4','ecfp6','maccs'):
            with np.load(ROOT/f'data/fp/{scheme}.npz') as f:
                ids = np.flatnonzero(f['is_query'] * f['mask_q_raw_tautomer'])
                rng = np.random.default_rng(11)
                family = f['fam']
                member = [rng.integers(1,k) if k>1 else 0 for k in f['n_fam']]
                alternative = family[np.arange(len(family)),member]
                lib, lib_counts = words_and_counts(alternative)
                inputs = {'canonical_index_query':f['lib_std'][ids],
                          'raw_query':f['q_raw_tautomer'][ids],
                          'query_standardized':f['q_std_tautomer'][ids],
                          'query_expansion_K3':np.load(RES/f'qexp_{scheme}_K3.npy',mmap_mode='r')[ids]}
            results = {}
            for kind, packed in inputs.items():
                q, qc = words_and_counts(packed)
                results['simulated_E',kind] = rank_bounds(lib,lib_counts,q,qc,ids)
            stored = audit[f'{scheme}|E_altlib_taut|tautomer'].item()
            np.testing.assert_array_equal(stored['qidx'],ids)
            for ranks, key in zip(results['simulated_E','canonical_index_query'],('rank_inclusive','rank_exclusive')):
                np.testing.assert_array_equal(ranks, stored[key])
            for kind, method, cap in [('query_standardized','query_standardized',1),('query_expansion_K3','query_expansion_input',3)]:
                rec = mitigation[f'{scheme}|{method}|{cap}'].item()
                np.testing.assert_array_equal(rec['qidx'],ids)
                results['same_rule',kind]=(rec['rank_inclusive'],rec['rank_exclusive'])
            for (index,method),(best,worst) in results.items():
                summaries.append(dict(scheme=scheme,index=index,method=method,n=len(ids),
                                      inclusive=int(sum(best==1)),unique=int(sum(worst==1))))
            for index in ('same_rule','simulated_E'):
                direct = results[index,'query_standardized']
                expansion = results[index,'query_expansion_K3']
                for j, pos in enumerate(ids):
                    records.append(dict(lib_pos=int(pos),scheme=scheme,index=index,
                                        direct_best=int(direct[0][j]),direct_worst=int(direct[1][j]),
                                        expanded_best=int(expansion[0][j]),expanded_worst=int(expansion[1][j])))
    for name,rows in [('index_stress_per_query',records),('index_stress_summary',summaries)]:
        with (RES/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(summaries,indent=1))


if __name__=='__main__':
    main()
