"""Panel and shared-connectivity component bootstrap checks for the two series."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
def connected(g):
    owner={}; parent={a:a for a in g.assay.unique()}
    def join(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]]
            a=parent[a]
        return a
    for a,b in zip(g.assay,g.source_block):
        if b not in owner:owner[b]=a
        else:parent[join(a)]=join(owner[b])
    return {k:join(k) for k in parent}
def bootstrap(df,cols,clusters,label):
    groups=df.groupby(['batch',clusters])[cols].sum()
    n=df.groupby(['batch',clusters]).size()
    points=groups.sum().to_numpy()/n.sum()
    rng=np.random.default_rng(20261213)
    sims=np.zeros((10000,len(cols)+1))
    for batch,g in groups.groupby(level=0):
        k=len(g)
        sims+=rng.multinomial(k,np.ones(k)/k,size=10000)@np.column_stack([n.loc[g.index].values,g.values])
    lo,hi=np.quantile(sims[:,1:]/sims[:,0,None],[.025,.975],axis=0)
    return [dict(cohort=label,clustering=clusters,units=len(groups),n=len(df),metric=c,total=df[c].sum(),
            mean=points[i],lo=lo[i],hi=hi[i])for i,c in enumerate(cols)]
def main():
    output=[];panels=[];keys=set();chem=set();papers=set()
    for label,r in [('initial',R),('repeat',R/'repeat')]:
        s=pd.read_csv(r/'structures.csv').query('reason=="kept"')
        meta=pd.read_csv(r/'assay_selection.csv').query('selected')
        assert meta.target.is_unique and meta.doi.str.lower().is_unique
        assert not keys&set(meta.target) and not papers&set(meta.doi.str.lower())
        blocks=set(s.source_block)|set(s.p_key.str[:14])|set(s.c_key.str[:14])
        assert not chem&blocks
        keys.update(meta.target);papers.update(meta.doi.str.lower());chem.update(blocks)
        comp=connected(s)
        q=pd.read_csv(r/'retrieval.csv.gz')
        t=q.loc[q['index'].eq('canonical')&q.both_unique].copy()
        t['count_changed']=t.top10_active_C.ne(t.top10_active_P).astype(int)
        t['only_ids']=t.top10_active_changed-t.count_changed
        t['better_changed']=t.top10_better_C.ne(t.top10_better_P).astype(int)
        t['better_net']=t.top10_better_C-t.top10_better_P
        t['component']=t.assay.map(comp)
        b=pd.read_csv(r/'budget_pairs.csv.gz').query("index=='canonical'").copy()
        b['component']=b.assay.map(comp)
        for v in ['cutoff','unfiltered','equal']:
            b[v]=b[v+'_m']-b[v+'_u']
        b['cutoff_minus_equal']=b.cutoff-b.equal
        b['matched_extra_10x']=b.cutoff_m-b.equal_m
        b['unmatched_extra_10x']=b.cutoff_u-b.equal_u
        b['slots_delta']=b.m_n-b.u_n
        b['empty_only_u']=((b.m_n>0)&(b.u_n==0)).astype(int)
        b['empty_only_m']=((b.u_n>0)&(b.m_n==0)).astype(int)
        for cl in ['assay','component']:
            for df,cols in [(t,['top10_list_changed','top10_active_changed','top10_active_delta','count_changed','only_ids','better_changed','better_net']),
                 (b,['cutoff','unfiltered','equal','cutoff_minus_equal','matched_extra_10x','unmatched_extra_10x','slots_delta','empty_only_u','empty_only_m'])]:
                df['batch']=df.set if cl=='assay' else label
                output+=bootstrap(df,cols,cl,label)
        p=t.groupby('assay').agg(n=('query','size'),active_changes=('top10_active_changed','sum'),count_changes=('count_changed','sum'),tenfold_switch=('better_changed','sum'),tenfold_net=('better_net','sum'))
        v=b.groupby('assay').agg(n_eligible=('query','size'),matched_only=('cutoff',lambda z:(z>0).sum()),unmatched_only=('cutoff',lambda z:(z<0).sum()),net_equal=('equal','sum'))
        panel=meta[['assay','target','target_name','doi','set','endpoint','n']].rename(columns={'n':'original_n'}).join(p,on='assay').join(v,on='assay')
        panel['component']=panel.assay.map(comp);panels.append(panel)
    final=pd.DataFrame(output)
    final.to_csv(R/'paired_intervals.csv',index=False)
    pd.concat(panels,ignore_index=True).to_csv(R/'all_panels.csv',index=False)
    print(final[final.metric.isin(['top10_active_changed','top10_active_delta','only_ids','better_changed','cutoff_minus_equal','cutoff','equal'])].round(6).to_string(index=False))
if __name__=='__main__':main()
