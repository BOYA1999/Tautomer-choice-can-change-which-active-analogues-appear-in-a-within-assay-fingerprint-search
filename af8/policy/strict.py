"""Post hoc threshold sensitivity and decomposition conditional on the two original retrieval outcomes."""
from policy import B, SERIES, KEY, count_stats, save, structure_rows, summarize
import numpy as np
import pandas as pd

def opportunity(x,s):
    z=structure_rows(s)
    results=[]
    pot={aid:g.set_index('compound') for aid,g in z.groupby('assay')}
    for assay,group in x.groupby('assay'):
        g=pot[assay]
        keys=g.source_block.to_numpy(); ach=g.achiral.to_numpy()
        nM=g.nM.to_numpy(dtype=float)
        names=g.index.to_numpy()
        lookup={name:i for i,name in enumerate(names)}
        for q,sub in group.groupby('query'):
            assert len(sub)==2 and set(sub.side)==set('PC')
            i=lookup[q]; delta=10*nM-nM[i]
            keep=(keys!=keys[i]) & (ach!=ach[i])
            avail=bool((keep & (delta<=1e-10)).any())
            strict=bool((keep & (delta < -1e-10)).any())
            assert sub.available.eq(int(avail)).all()
            assert abs(sub.query_nM.iloc[0]-nM[i])<1e-7
            union=set('|'.join(sub.base_ids).split('|'))
            idx=[lookup[k] for k in union]
            assert keep[idx].all()
            equal=int((np.abs(delta[idx])<=1e-10).any())
            for row in sub.itertuples():
                dat=dict(series=s,assay=assay,query=q,side=row.side,
                         any_equal=equal,strict_available=int(strict))
                for mode in ('base','adaptive','hybrid'):
                    seq=getattr(row,mode+'_ids').split('|')
                    assert len(seq)==10 and set(seq)<=union
                    scores=delta[[lookup[j] for j in seq]]
                    assert int((scores<=1e-10).any())==getattr(row,mode)
                    dat[mode+'_strict']=int((scores < -1e-10).any())
                results.append(dat)
    return pd.DataFrame(results)

def states(x):
    u=x[x.side=='P'].set_index(['assay','query']).base
    v=x[x.side=='C'].set_index(['assay','query']).base
    assert len(u)==len(v)==len(x)//2
    code=(u*2+v).map({0:'neither',1:'C_only',2:'P_only',3:'both'})
    return x.join(code.rename('state'),on=['assay','query'],validate='many_to_one')

def run():
    # Only the common self-first, fingerprint-changed population is eligible for
    # the primary comparisons. Rebuild eligibility independently of opportunities.
    all_data=pd.read_csv(B/'lists.csv.gz')
    data=all_data[(all_data.unique_first==1)&(all_data.fp_changed==1)].copy()
    detail=[]; summary=[]; groups=[]; panel=[]; loo=[]
    for series in SERIES:
        s=data[data.series==series].copy()
        u=opportunity(s,series)
        t=s.merge(u,on=KEY,validate='one_to_one')
        assert len(t)==len(s)
        detail.append(t)
        for rule in ('inclusive','strict','remove_any_boundary'):
            if rule=='strict':
                f=t[t.strict_available==1].copy()
                for k in ['base','adaptive','hybrid']:f[k]=f[k+'_strict']
            else:
                f=t[t.available==1].copy()
                if rule=='remove_any_boundary':
                    f=f[f.any_equal==0]
            f=states(f)
            none=f[f.state=='neither']
            assert not none[['adaptive','hybrid']].to_numpy().any()
            full=summarize(f,rule,panel,loo)
            full.update(
                changed_unique_queries=len(s)//2,
                query_pairs_at_boundary=int(t.any_equal.sum()//2),
                switches=int(f.state.isin(['P_only','C_only']).sum()//2))
            summary.append(full)
            for key in ['both','neither','P_only','C_only','only_one']:
                z=f[f.state==key] if key!='only_one' else f[f.state.isin(['P_only','C_only'])]
                stats=count_stats(z) if len(z) else {k:0 for k in count_stats(f)}
                if not len(z):
                    for k in list(stats):
                        if k.endswith('_pp') or k.endswith('_pct'):stats[k]=np.nan
                groups.append(dict(series=series,rule=rule,state=key,denominator_lists=len(f),**stats))
    save(pd.concat(detail,ignore_index=True),'threshold_lists.csv.gz')
    save(pd.DataFrame(summary),'threshold_summary.csv')
    save(pd.DataFrame(groups),'decomposition.csv')
    print(pd.DataFrame(summary)[['series','cohort','queries','base','adaptive','hybrid','switches']].to_string(index=False))
    print(pd.DataFrame(groups).query("rule=='inclusive' and state in ['both','neither','only_one']")[['series','state','queries','base','adaptive','hybrid','adaptive_vs_base_gain','adaptive_vs_base_loss','hybrid_vs_base_gain','hybrid_vs_base_loss']].to_string(index=False))

if __name__=='__main__':run()
