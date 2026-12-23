"""Matched ECFP4 neighbour changes for raw and standardised variants, conditional on the raw subgroup."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256sum(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def bit_integer(packed_row):
    return int.from_bytes(packed_row.tobytes(), 'little')


def search(query, index, sizes, own):
    query = bit_integer(query)
    common = np.fromiter(((query & x).bit_count() for x in index),
                         dtype=np.int16, count=len(index))
    union = sizes + query.bit_count() - common
    similarity = np.divide(common.astype(np.float32), np.maximum(union, 1))
    target_score = similarity[own]
    similarity[own] = -1.0
    best = 1 + int((similarity > target_score).sum())
    worst = 1 + int((similarity >= target_score).sum())

    # Match the published NumPy 1.26.4 partition/sort convention at a score tie.
    scores = np.full(10, -1.0, dtype=np.float32)
    ids = np.full(10, -1, dtype=np.int64)
    block_size = 20000
    for start in range(0, len(index), block_size):
        block = similarity[start:start + block_size]
        k = min(10, len(block))
        local = np.argpartition(-block, k - 1)[:k]
        candidates = np.concatenate((scores, block[local]))
        candidate_ids = np.concatenate((ids, local + start))
        order = np.argsort(-candidates,kind='quicksort')[:10]
        scores,ids = candidates[order],candidate_ids[order]
    cutoff_tied = int((similarity >= scores[-1]).sum() > 10)
    return set(ids), best, worst, cutoff_tied


def as_set(column):
    return set(map(int, column.split('|')))


def summarise(subset, name, seed, boot):
    b = subset.B_replaced.to_numpy()
    c = subset.C_replaced.to_numpy()
    delta = b - c
    rng = np.random.default_rng(seed)
    means = np.empty((boot,3), dtype=float)
    for i in range(boot):
        indices = rng.integers(0, len(b), size=len(b))
        means[i] = (b[indices].mean(),c[indices].mean(),delta[indices].mean())
    lower, upper = np.percentile(means,[2.5,97.5],axis=0)
    q1, median, q3 = np.percentile(b,[25,50,75])
    return dict(group=name,n=len(b),B_sum=int(b.sum()),C_sum=int(c.sum()),
                B_mean=b.mean(),C_mean=c.mean(),B_minus_C_mean=delta.mean(),
                B_lo=lower[0],B_hi=upper[0],C_lo=lower[1],C_hi=upper[1],
                B_minus_C_lo=lower[2],B_minus_C_hi=upper[2],
                B_q1=q1,B_median=median,B_q3=q3,
                B_ge_6=int((b>=6).sum()),B_all_10=int((b==10).sum()),
                C_same_fingerprint_as_canonical=int(subset.C_fp_equal_canonical.sum()))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    home = Path(__file__).resolve().parents[1]
    cli.add_argument('--matrix', type=Path, default=home/'data/fp/ecfp4.npz')
    args = cli.parse_args()
    matrix, results = args.matrix, home/'results'
    archive=pd.read_csv(results/'paired_neighbours.csv')
    archive=archive[archive.scheme.eq('ecfp4')].set_index('lib_pos')
    with np.load(matrix) as f:
        positions=np.flatnonzero(f['is_query'] & f['mask_q_raw_tautomer'])
        packed=f['lib_std']
        alt=f['q_raw_tautomer'][positions]
        std=f['q_std_tautomer'][positions]
    np.testing.assert_array_equal(archive.index.to_numpy(),positions)
    library=[bit_integer(row) for row in packed]
    sizes=np.array([row.bit_count() for row in library],dtype=np.int16)
    # Recompute five canonical and five raw lists/ranks/cutoff flags from all 100,000 records.
    for i in (12,145,460,640,1432):
        pos=positions[i]
        row=archive.loc[pos]
        for prefix,query in [('canonical',packed[pos]),('raw',alt[i])]:
            got=search(query,library,sizes,pos)
            expected=(as_set(row[prefix+'_top10']),row[prefix+'_best'],
                      row[prefix+'_worst'],row[prefix+'_cutoff_tied'])
            assert got == expected,(pos,prefix)

    rows=[]
    for i, pos in enumerate(positions):
        row=archive.loc[pos]
        base=as_set(row.canonical_top10)
        raw=as_set(row.raw_top10)
        assert len(base)==len(raw)==10 and pos not in base and pos not in raw
        b_replaced=10-len(base & raw)
        assert b_replaced==row.replaced
        identical=np.array_equal(packed[pos],std[i])
        if identical:
            c_ids = base
            c_replaced=0
            c_worst=row.canonical_worst
        else:
            c_ids,_,c_worst,_=search(std[i],library,sizes,pos)
            c_replaced=10-len(base & c_ids)
        rows.append(dict(lib_pos=int(pos),B_unique_both=bool(row.canonical_worst==1 and row.raw_worst==1),
                         B_clear_cutoffs=bool(row.canonical_cutoff_tied==0 and row.raw_cutoff_tied==0),
                         B_replaced=b_replaced,C_replaced=c_replaced,C_worst=int(c_worst),
                         C_fp_equal_canonical=bool(identical),
                         C_top10_members="|".join(str(v) for v in sorted(c_ids))))
    data=pd.DataFrame(rows)
    audit=pd.read_csv(results/'study1_audit.csv').query("scheme == 'ecfp4' and kind == 'tautomer'").set_index('config')
    np.testing.assert_allclose([data.B_replaced.mean(),data.C_replaced.mean()],
                               [audit.loc['B_std_lib_rawq','replaced'],audit.loc['C_std_std','replaced']],
                               rtol=0,atol=1e-12)
    data.to_csv(results/'matched_preprocessing_per_query.csv',index=False)
    stable=data[data.B_unique_both]
    groups={'all_eligible':data,'B_unique_first_both':stable,
            'B_unique_first_both_and_B_clear_cutoffs':stable[stable.B_clear_cutoffs],
            'canonical_raw_and_C_unique_first':stable[stable.C_worst.eq(1)]}
    seed,boot=20261210,10000
    summary=pd.DataFrame([summarise(g,n,seed,boot) for n,g in groups.items()])
    summary.to_csv(results/'matched_preprocessing_summary.csv',index=False)
    metadata=dict(matrix_sha256=sha256sum(matrix),paired_lists_sha256=sha256sum(results/'paired_neighbours.csv'),
                  seed=seed,bootstrap_replicates=boot,versions={'numpy':np.__version__,'pandas':pd.__version__},
                  bootstrap_unit='Compound query pair on this fixed index, with the generated drawing held fixed. Intervals are pointwise.',
                  groups='All B subgroups are fixed using B membership only. The fourth subgroup separately requires C to rank the compound uniquely first.')
    (results/'matched_preprocessing_meta.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    print(summary[['group','n','B_sum','C_sum','B_mean','C_mean','B_lo','B_hi']].to_string(index=False))


if __name__=='__main__':
    main()
