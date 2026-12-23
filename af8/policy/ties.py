"""Post hoc tie sensitivity. Reverse the registration-order tie break consistently."""
from policy import B, KEY, SERIES, save, structure_rows, select, summarize
from functools import lru_cache
import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)

@lru_cache(maxsize=20000)
def fingerprint(smiles):
    return gen.GetFingerprint(Chem.MolFromSmiles(smiles))

def rankings(sim, ids, idx):
    # Stable sorting makes the incoming id order the secondary key.
    rev=idx[::-1]
    forward=idx[np.argsort(-sim[idx],kind='stable')]
    reverse=rev[np.argsort(-sim[rev],kind='stable')]
    assert len(idx)>10
    return (ids[forward[:10]].tolist(),ids[reverse[:10]].tolist(),
            int(sim[forward[9]]>sim[forward[10]]),
            int(np.unique(sim[forward[:10]]).size==10))

def rerank(t,s):
    frame=structure_rows(s)
    frame['id_number']=frame.compound.str.extract(r'(\d+)$')[0].astype('int64')
    rows=[]
    for assay,sub in t.groupby('assay',sort=True):
        z=frame[frame.assay==assay].sort_values('id_number')
        assert z.id_number.is_unique
        idx=z.set_index('compound')
        names=z.compound.to_numpy()
        position={q:i for i,q in enumerate(names)}
        lib=[fingerprint(x) for x in z.canonical]
        nM=idx.nM.to_dict()
        ach=z.achiral.to_numpy()
        keys=z.source_block.to_numpy()
        for q,pair in sub.groupby('query',sort=True):
            i=position[q]
            assert len(pair)==2 and set(pair.side)=={'P','C'}
            mask=np.flatnonzero((keys!=keys[i])&(ach!=ach[i]))
            r={}
            for side,vec in [('P',fingerprint(idx.parent[q])),('C',lib[i])]:
                sim=np.array(DataStructs.BulkTanimotoSimilarity(vec,lib))
                assert np.sum(sim>=sim[i])==1
                r[side]=rankings(sim,names,mask)
            clear=r['P'][2]*r['C'][2]
            inner=r['P'][3]*r['C'][3]
            assert pair.clear10.eq(clear).all()
            for raw in pair.itertuples(index=False):
                side=raw.side
                other='P' if side=='C' else 'C'
                assert '|'.join(r[side][0])==raw.base_ids
                base=r[side][1]
                ad,hy,d,tie=select(base,r[other][1])
                rec=dict(series=s,assay=assay,query=q,side=side,block=raw.block,clear10=clear,
                         clear_internal=inner,turnover=d,equal_rank=tie,
                         adaptive_swaps=len(set(ad)-set(base)),hybrid_swaps=len(set(hy)-set(base)))
                for m,lst in [('base',base),('adaptive',ad),('hybrid',hy)]:
                    rec[m]=int(any(10*nM[x]<=nM[q]+1e-10 for x in lst))
                    rec[m+'_ids']='|'.join(lst)
                    rec[m+'_reordered']=int(rec[m+'_ids']!=getattr(raw,m+'_ids'))
                    rec[m+'_set_changed']=int(set(lst)!=set(getattr(raw,m+'_ids').split('|')))
                    rec[m+'_hit_changed']=int(rec[m]!=getattr(raw,m))
                    if clear and (inner or m=='base'):
                        assert not rec[m+'_set_changed']
                        assert not rec[m+'_hit_changed']
                rows.append(rec)
    out=pd.DataFrame(rows)
    assert len(out)==len(t) and not out.duplicated(KEY).any()
    return out

def run():
    data=pd.read_csv(B/'lists.csv.gz')
    results=[]; details=[]
    for s in SERIES:
        t=data[data.series.eq(s)&data.eligible.eq(1)]
        f=rerank(t,s)
        details.append(f)
        for name,keep in [('reverse_id',f.base.notna()),('reverse_id_clear10',f.clear10.eq(1)),
                          ('clear_all_ranks',f.clear10.eq(1)&f.clear_internal.eq(1))]:
            g=f[keep]
            if g.empty:
                continue
            stats=summarize(g,name,[],[])
            stats.update(rdkit_version=rdkit.__version__)
            for k in ['base','adaptive','hybrid']:
                for j in ['_reordered','_set_changed','_hit_changed']:
                    stats[k+j]=int(g[k+j].sum())
            results.append(stats)
    results=pd.DataFrame(results)
    save(results,'tie_summary.csv')
    save(pd.concat(details,ignore_index=True),'reverse_lists.csv.gz')
    print(results[['series','cohort','lists','base','adaptive','hybrid','adaptive_vs_base_gain',
                   'adaptive_vs_base_loss','base_hit_changed','adaptive_hit_changed','hybrid_hit_changed']].to_string(index=False))

if __name__=='__main__':run()
