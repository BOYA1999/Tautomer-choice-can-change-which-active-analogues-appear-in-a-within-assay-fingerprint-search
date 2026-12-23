"""Replay the two ten-neighbour lists used for each raw tautomer search in B.

The rank-one subgroup and the tie-free sensitivity check are descriptive, post hoc analyses.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import retrieval

ROOT = Path(__file__).resolve().parents[1]
FP_NAMES = ('ecfp4','ecfp6','maccs','atompair','torsion','rdkit')


def replay(path, archived, reference):
    with np.load(path) as fp:
        ids = np.flatnonzero(fp['is_query'] & fp['mask_q_raw_tautomer'])
        dim = int(fp['dim'][0])
        index = retrieval.unpack(fp['lib_std'], dim)
        alternative = retrieval.unpack(fp['q_raw_tautomer'][ids], dim)
    np.testing.assert_array_equal(ids, archived['qidx'])
    valid = np.ones(len(ids), dtype=bool)
    norm = index.sum(1)

    def search(query):
        return retrieval.run_retrieval(query,index,ids,valid,topk=10,ln=norm,check_boundary=True)

    canonical = search(index[ids])
    raw = search(alternative)
    for column in ('rank_inclusive','rank_exclusive'):
        np.testing.assert_array_equal(raw[column],archived[column])
    rows = []
    for i, pos in enumerate(ids):
        base_ids = canonical['top_idx'][i].tolist()
        raw_ids = raw['top_idx'][i].tolist()
        kept = len(set(base_ids).intersection(raw_ids))
        assert pos not in base_ids and pos not in raw_ids and len(set(base_ids)) == len(set(raw_ids)) == 10
        rows.append({'scheme':path.stem, 'lib_pos':pos,
                     'canonical_best':canonical['rank_inclusive'][i], 'canonical_worst':canonical['rank_exclusive'][i],
                     'raw_best':raw['rank_inclusive'][i], 'raw_worst':raw['rank_exclusive'][i],
                     'canonical_cutoff_tied':int(canonical['cutoff_tied'][i]), 'raw_cutoff_tied':int(raw['cutoff_tied'][i]),
                     'replaced':10-kept, 'canonical_top10':'|'.join(map(str,base_ids)), 'raw_top10':'|'.join(map(str,raw_ids))})
    data = pd.DataFrame(rows)
    np.testing.assert_allclose(data.replaced.mean(),reference.replaced,rtol=0,atol=1e-12)
    np.testing.assert_allclose(((10-data.replaced)/(10+data.replaced)).mean(),reference.jaccard,rtol=0,atol=1e-12)
    return data


def write_summary(records, destination):
    rows = []
    for name, data in records.groupby('scheme',sort=False):
        unique = data[(data.canonical_worst==1) & (data.raw_worst==1)]
        clear = unique[(unique.canonical_cutoff_tied==0) & (unique.raw_cutoff_tied==0)]
        for label, subset in [('all',data),('unique_first_both',unique),('unique_first_both_clear_cutoffs',clear)]:
            rows.append({'scheme':name,'group':label,'n':len(subset),'mean_replaced':subset.replaced.mean()})
    pd.DataFrame(rows).to_csv(destination,index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrices', type=Path, default=ROOT/'data/fp')
    args = parser.parse_args()
    res = ROOT/'results'
    audit = pd.read_csv(res/'study1_audit.csv')
    refs = audit[(audit.config=='B_std_lib_rawq') & (audit.kind=='tautomer')].set_index('scheme')
    tables = []
    with np.load(res/'study1_per_query.npz',allow_pickle=True) as archive, threadpool_limits(limits=8,user_api='blas'):
        for name in FP_NAMES:
            data = replay(args.matrices/(name+'.npz'),archive[name+'|B_std_lib_rawq|tautomer'].item(),refs.loc[name])
            tables.append(data)
            unique = data[(data.canonical_worst==1) & (data.raw_worst==1)]
            clear = unique[(unique.canonical_cutoff_tied==0) & (unique.raw_cutoff_tied==0)]
            print(name, 'all:',len(data),data.replaced.mean(), 'both uniquely first:',len(unique),unique.replaced.mean(),
                  'also clear at tenth:',len(clear),clear.replaced.mean(),flush=True)
    records = pd.concat(tables,ignore_index=True)
    records.to_csv(res/'paired_neighbours.csv',index=False)
    write_summary(records,res/'paired_neighbour_summary.csv')


if __name__=='__main__':
    main()
