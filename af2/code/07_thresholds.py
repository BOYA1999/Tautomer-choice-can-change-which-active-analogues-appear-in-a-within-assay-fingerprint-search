"""Exploratory crossed-index check and independent retrieval reconstruction using integer bitsets."""
from pathlib import Path
from fractions import Fraction
import numpy as np,pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
R=Path(__file__).resolve().parents[1]/'results'
fp=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def packed(s):return int(fp.GetFingerprint(Chem.MolFromSmiles(s)).ToBitString(),2)
def main():
    g=pd.read_csv(R/'structures.csv').query('reason=="kept"').copy()
    g['num']=g.compound.str[6:].astype(int)
    t=pd.read_csv(R/'retrieval.csv.gz')
    t['self_sim']=np.nan
    t['nearest_10x_P']=0
    t['nearest_10x_C']=0
    known=t.set_index(['assay','query','index']).sort_index()
    rows=[];case=[];nsearch=0
    for assay,d in g.groupby('assay'):
        d=d.set_index('compound')
        vals=d.nM.to_dict()
        key=d.source_block.to_dict();struct=d.achiral.to_dict()
        fps={n:{cid:packed(s)for cid,s in d[n].items()}for n in ['parent','canonical']}
        ids=d.sort_values('num').index.tolist()
        for q in ids:
            if vals[q]>1000:continue
            elig=[c for c in ids if key[c]!=key[q] and struct[c]!=struct[q]]
            p,c=fps['parent'][q],fps['canonical'][q]
            match=(p&c).bit_count()/(p|c).bit_count()
            for name,lib in fps.items():
                ref=known.loc[(assay,q,name)]
                out=dict(assay=assay,query=q,index=name,self_sim=match)
                for which,query in [('P',p),('C',c)]:
                    sim={j:(query&lib[j]).bit_count()/(query|lib[j]).bit_count() for j in ids}
                    rank=sum(x>=sim[q] for x in sim.values())
                    assert rank==ref['parent_worst' if which=='P' else 'canonical_worst']
                    order=sorted(elig,key=lambda i:-sim[i])
                    assert order[:10]==ref[which+'_ids'].split('|')
                    assert len(order)==ref.n_candidates
                    nsearch+=1
                    out['nearest_10x_'+which]=next((k for k,v in enumerate(order,1) if 10*vals[v]<=vals[q]+1e-10),0)
                    if name=='canonical' and q in {'CHEMBL184913','CHEMBL363922','CHEMBL361517'}:
                        for j,mol in enumerate(order,1):
                            case.append(dict(assay=assay,query=q,query_nM=vals[q],form=which,rank=j,candidate=mol,nM=vals[mol],score=sim[mol],fold=vals[q]/vals[mol],
                                    best_rank=1+sum(sim[v]>sim[mol]for v in elig),worst_rank=sum(sim[v]>=sim[mol]for v in elig)))
                rows.append(out)
    print('Full-list/rank checks:',nsearch,flush=True)
    ck=pd.DataFrame(rows)
    ck.to_csv(R/'rank_check.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    if case:pd.DataFrame(case).to_csv(R/'case_ranking.csv',index=False)
    t=t.drop(columns=['self_sim','nearest_10x_P','nearest_10x_C']).merge(ck,on=['assay','query','index'],validate='one_to_one')
    assert len(t)==len(known)
    a=t[t['index'].eq('canonical')].set_index(['assay','query']).sort_index()
    b=t[t['index'].eq('parent')].set_index(['assay','query']).sort_index()
    assert a.index.equals(b.index)
    both=a.both_unique & b.both_unique
    vals=g.set_index(['assay','compound']).nM.to_dict()
    def scores(x,tag):
        ids=np.array([r.split('|') for r in x[tag+'_ids']])
        sims=np.array([list(map(float,r.split('|'))) for r in x[tag+'_T']])
        potency=np.array([[vals[(a,i)] for i in r] for a,r in zip(x.index.get_level_values(0),ids)])
        better=(potency*10<=x.nM.to_numpy()[:,None]+1e-10)
        return sims,potency,better
    results=[]
    for index,df in [('canonical',a),('parent',b)]:
        m=scores(df,'C' if index=='canonical' else 'P')
        u=scores(df,'P' if index=='canonical' else 'C')
        for threshold in [0,.4,.5,.6,.7,.8]:
            def measure(z):
                ok=z[0]>=threshold
                return ok.sum(1),((z[1]<=1000)&ok).sum(1),(ok&z[2]).any(1)
            sizeM,hitsM,anyM=measure(m)
            sizeU,hitsU,anyU=measure(u)
            for sample,which in [('both_indices',both),('both_indices_same_key',both&df.same_key),
                     ('both_indices_no_CLK2',both&df.index.get_level_values(0).to_series(index=df.index).ne('CHEMBL5363955')),
                     ('unique_this_index',df.both_unique)]:
                for focus,selected in [('rank_only',which),('target_passes',which & df.self_sim.ge(threshold))]:
                    for group in sorted(df.set.unique())+['pooled']:
                        take=(selected if group=='pooled' else selected&df.set.eq(group)).values
                        if not take.sum():continue
                        row=dict(set=group,index=index,sample=sample,scope=focus,threshold=threshold,n=int(take.sum()),panels=df[take].index.get_level_values(0).nunique())
                        y=pd.DataFrame(dict(panel=df.index.get_level_values(0)[take],set=df.set.values[take],
                            slots_M=sizeM[take],slots_U=sizeU[take],active_M=hitsM[take],active_U=hitsU[take],
                            better_M=anyM[take],better_U=anyU[take],only_M=(anyM&~anyU)[take],only_U=(anyU&~anyM)[take],
                            empty_only_U=((sizeM>0)&(sizeU==0))[take],empty_only_M=((sizeU>0)&(sizeM==0))[take],
                            both_full=((sizeM==10)&(sizeU==10))[take]))
                        row.update({k:int(y[k].sum())for k in y.columns[2:]})
                        y['diff']=y.better_M.astype(int)-y.better_U.astype(int)
                        groups=y.groupby(['set','panel']).agg(n=('diff','size'),delta=('diff','sum'))
                        row.update(delta=y['diff'].mean(),macro=(groups.delta/groups.n).mean(),panels_gain=int((groups.delta>0).sum()),panels_loss=int((groups.delta<0).sum()))
                        if group=='pooled' and sample in ['both_indices','both_indices_same_key'] and threshold in [0,.5]:
                            rng=np.random.default_rng(20261213)
                            bt=np.zeros((10000,2))
                            for _,block in groups.groupby(level=0):
                                n=len(block)
                                bt+=rng.multinomial(n,np.ones(n)/n,size=10000)@block[['n','delta']].values
                            row['lo'],row['hi']=np.percentile(bt[:,1]/bt[:,0],[2.5,97.5])
                        results.append(row)
    full=pd.DataFrame(results)
    full.to_csv(R/'thresholds.csv',index=False)
    print(full[(full.set=='pooled')&(full['sample'].isin(['both_indices','both_indices_same_key']))&full.scope.eq('target_passes')&full.threshold.isin([0,.5,.7])][['sample','index','threshold','n','only_M','only_U','empty_only_U','empty_only_M','delta','lo','hi','panels_gain','panels_loss']].round(4).to_string(index=False))
if __name__=='__main__':main()
