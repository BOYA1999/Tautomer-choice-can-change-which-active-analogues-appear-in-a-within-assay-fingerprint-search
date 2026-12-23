"""Rank without activity labels. Measure the consequences of two query forms on each fixed index."""
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def rank(query,library,own,eligible):
    t=np.asarray(DataStructs.BulkTanimotoSimilarity(query,library))
    # Candidate rows are already ordered by numeric ChEMBL ID.
    idx=eligible[np.argsort(-t[eligible],kind='stable')]
    assert len(idx)>=11 and own not in idx
    return int((t>=t[own]).sum()),idx[:10],t[idx[:10]],bool(t[idx[9]]==t[idx[10]]),bool(t[idx[4]]==t[idx[5]])
def main():
    g=pd.read_csv(R/'structures.csv').query('reason=="kept"').copy()
    g['cid_num']=g.compound.str[6:].astype(int)
    out=[]
    for (series,assay),d in g.groupby(['set','assay']):
        d=d.sort_values('cid_num').reset_index(drop=True)
        assert d.compound.is_unique and d.target.nunique()==d.endpoint.nunique()==1
        fps={key:[gen.GetFingerprint(Chem.MolFromSmiles(x)) for x in d[key]] for key in ['parent','canonical']}
        cids=d.compound.to_numpy()
        key=d.source_block.to_numpy()
        struct=d.achiral.to_numpy()
        values=d.nM.to_numpy()
        for i,row in enumerate(d.itertuples(index=False)):
            if row.nM>1000: continue
            mask=(key!=key[i]) & (struct!=struct[i])
            eligible=np.flatnonzero(mask)
            changed=fps['parent'][i]!=fps['canonical'][i]
            assert changed== (not row.same_fp)
            for index in ['canonical','parent']:
                p=rank(fps['parent'][i],fps[index],i,eligible)
                c=p if not changed else rank(fps['canonical'][i],fps[index],i,eligible)
                record=dict(set=series,assay=assay,target=row.target,endpoint=row.endpoint,query=row.compound,
                        nM=row.nM,index=index,n_candidates=len(eligible),fp_changed=changed,same_block=row.same_block,
                        same_key=row.same_key,supplied_is_parent=row.supplied_is_parent,
                        both_unique=p[0]==c[0]==1,clear10=not (p[3] or c[3]),clear5=not (p[4] or c[4]),
                        parent_worst=p[0],canonical_worst=c[0],
                        available_100=int((values[eligible]<=100).sum()),
                        available_10x=int((10*values[eligible]<=row.nM+1e-10).sum()))
                for name,obj in [('P',p),('C',c)]:
                    xx=obj[1]
                    record[name+'_ids']='|'.join(cids[xx])
                    record[name+'_T']='|'.join(format(x,'.12g') for x in obj[2])
                for tag,k,threshold in [('top10',10,0),('top5',5,0),('sim50',10,.5)]:
                    a=set(p[1][:k][p[2][:k]>=threshold])
                    b=set(c[1][:k][c[2][:k]>=threshold])
                    an={x for x in a if values[x]<=1000}
                    bn={x for x in b if values[x]<=1000}
                    fields=dict(p_size=len(a),c_size=len(b),list_changed=int(a!=b),lost=len(a-b),gained=len(b-a),
                        active_changed=int(an!=bn),active_lost=len(an-bn),active_gained=len(bn-an),
                        active_P=len(an),active_C=len(bn),active_delta=len(bn)-len(an),
                        better_P=int(any(10*values[x]<=row.nM+1e-10 for x in a)),
                        better_C=int(any(10*values[x]<=row.nM+1e-10 for x in b)),
                        strong_P=int(any(values[x]<=100 for x in a)),strong_C=int(any(values[x]<=100 for x in b)))
                    record.update({tag+'_'+key:val for key,val in fields.items()})
                out.append(record)
    results=pd.DataFrame(out)
    assert results.groupby(['assay','query']).size().eq(2).all()
    assert results.loc[~results.fp_changed,'top10_list_changed'].sum()==0
    assert len(results)==2*g.nM.le(1000).sum()
    results.to_csv(R/'retrieval.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for (label,index),df in results.groupby(['set','index']):
        for group,d in [('all',df),('first',df[df.both_unique]),('changed',df[df.both_unique&df.fp_changed])]:
            print(label,index,group,'n',len(d),'assays',d.assay.nunique(),'changes',d.top10_list_changed.sum(),
                  'active changes',d.top10_active_changed.sum(),'records',d.top10_lost.mean(),
                  'active P,C',d.top10_active_P.mean(),d.top10_active_C.mean(),
                  'tenfold only P/C',sum(d.top10_better_P>d.top10_better_C),sum(d.top10_better_P<d.top10_better_C),
                  'strong only P/C',sum(d.top10_strong_P>d.top10_strong_C),sum(d.top10_strong_P<d.top10_strong_C))
if __name__=='__main__':main()
