"""Point estimates, panel-level bootstrap intervals, directions and influence."""
from pathlib import Path
import numpy as np,pandas as pd, json
from collections import Counter
R=Path(__file__).resolve().parents[1]/'results'
def measures(t,k):
    q=t.filter(regex='^'+k+'_').rename(columns=lambda c:c[len(k)+1:]).copy()
    q['active_count_changed']=q.active_C.ne(q.active_P).astype(int)
    for key in ['better','strong','active']:
        a,b=q[key+'_P'],q[key+'_C']
        q[key+'_P_only' if key!='active' else 'active_P_higher']=(a>b).astype(int)
        q[key+'_C_only' if key!='active' else 'active_C_higher']=(b>a).astype(int)
        q[key+'_different']=(a!=b).astype(int)
        q[key+'_delta']=b-a
    q['any_qualifying']=((q.p_size+q.c_size)>0).astype(int)
    q['both_qualifying']=((q.p_size>0)&(q.c_size>0)).astype(int)
    q['same_active_count_diff_ids']=q.active_changed-q.active_count_changed
    q['available_10x']=t.available_10x.gt(0).astype(int)
    q['fp_change']=t.fp_changed.astype(int)
    return q
def main():
    source=pd.read_csv(R/'retrieval.csv.gz')
    main=source[source['index']=='canonical']
    d=main[main.both_unique].copy()
    meta=pd.read_csv(R/'assay_selection.csv').query('selected')
    per=[];inference=[];sens=[];infl=[]
    for name in ['A','B','pooled']:
        use=lambda f:f if name=='pooled' else f[f.set==name]
        f=use(d)
        a=use(main)
        alt=use(source[source['index'].eq('parent')&source.both_unique])
        for label,t,k in [('all_activity_queries',a,'top10'),('both_unique',f,'top10'),
               ('both_unique_different_fp',f[f.fp_changed],'top10'),('both_unique_same_key',f[f.same_key],'top10'),
               ('both_unique_same_block',f[f.same_block],'top10'),('both_unique_tie_free',f[f.clear10],'top10'),
               ('both_unique_source_parent',f[f.supplied_is_parent],'top10'),
               ('both_unique_possible_10x',f[f.available_10x>0],'top10'),
               ('both_unique_K5',f,'top5'),('both_unique_K5_clear',f[f.clear5],'top5'),
               ('both_unique_threshold_050',f,'sim50'),
               ('both_unique_fixed_parent',alt,'top10'),
               ('both_unique_excluding_CLK2',f[f.assay!='CHEMBL5363955'],'top10')]:
            q=measures(t,k)
            s=dict(set=name,scope=label,n=len(q),assays=t.assay.nunique())
            s.update(q.sum().to_dict())
            sens.append(s)
        q=measures(f,'top10')
        count=f.groupby(['set','assay']).size()
        agg=q.groupby([f.set,f.assay]).sum()
        assert count.index.equals(agg.index)
        if name!='pooled':
            per.append(agg.assign(n=count).reset_index())
        metrics=['list_changed','active_changed','active_count_changed','same_active_count_diff_ids','active_delta','better_different','better_delta','strong_different','lost','active_lost','active_gained']
        counts=agg[metrics].values
        denominators=count.to_numpy()
        rng=np.random.default_rng(20261213)
        # Each bootstrap redraws complete panels with replacement, within set.
        weights=np.zeros((10000,len(count)),dtype=float)
        for split in count.index.get_level_values(0).unique():
            cols=np.flatnonzero(count.index.get_level_values(0)==split)
            weights[:,cols]=rng.multinomial(len(cols),np.ones(len(cols))/len(cols),size=10000)
        micro=weights@counts/(weights@denominators)[:,None]
        macro=weights@(counts/denominators[:,None])/len(count)
        for j,m in enumerate(metrics):
            y=counts[:,j]
            leave=(y.sum()-y)/(denominators.sum()-denominators)
            for est,pt,draws in [('query',y.sum()/denominators.sum(),micro[:,j]),('equal_panel',(y/denominators).mean(),macro[:,j])]:
                lo,hi=np.quantile(draws,[.025,.975])
                inference.append(dict(set=name,metric=m,weighting=est,n=len(f),panels=len(count),estimate=pt,lo=lo,hi=hi))
            for pair,pt in zip(count.index,leave):infl.append(dict(set=name,metric=m,omitted=pair[1],estimate=pt))
    ss=pd.DataFrame(sens)
    ss.to_csv(R/'sensitivity_totals.csv',index=False)
    by=pd.concat(per,ignore_index=True).merge(meta[['assay','target','target_name','endpoint','doi','year']],on='assay')
    by.to_csv(R/'per_assay.csv',index=False)
    pd.DataFrame(infl).to_csv(R/'omit_one_panel.csv',index=False)
    inf=pd.DataFrame(inference)
    inf.to_csv(R/'intervals.csv',index=False)
    print(inf[(inf.set=='pooled')&inf.metric.isin(['active_changed','active_delta','better_different','better_delta','active_count_changed'])].to_string(index=False))
    print(ss.query('set=="pooled"')[['scope','n','list_changed','active_changed','active_count_changed','active_delta','better_P_only','better_C_only','strong_P_only','strong_C_only']].to_string(index=False))
    vals=pd.read_csv(R/'structures.csv').query('reason=="kept"').set_index(['assay','compound']).nM.to_dict()
    choices=[]
    for r in d[d.top10_better_P.ne(d.top10_better_C)].itertuples():
        side='P' if r.top10_better_P else 'C'
        for k,(idn,s) in enumerate(zip(getattr(r,side+'_ids').split('|'),getattr(r,side+'_T').split('|')),1):
            y=vals[(r.assay,idn)]
            if y*10<=r.nM+1e-10:
                choices.append(dict(set=r.set,assay=r.assay,query=r.query,query_nM=r.nM,side=side,candidate=idn,candidate_nM=y,fold=r.nM/y,rank=k,similarity=s,same_key=r.same_key,clear=r.clear10))
    pd.DataFrame(choices).to_csv(R/'tenfold_discordances.csv',index=False)
    out=[]
    for label,t in [('controlled',pd.read_csv(R/'controlled_checks.csv')),('deposited',pd.read_csv(R/'deposited_checks.csv'))]:
        if label=='controlled':
            t=t[t.B_unique_both]
            groups={'unique':t,'same_block':t[t.first_block_same==1],'same_block_clear':t[(t.first_block_same==1)&t.B_clear_cutoffs],
                    'same_block_no_aromatic_loss':t[(t.first_block_same==1)&t.aromatic_rings_lost.eq(0)],'residual_fp':t[~t.C_fp_equal_canonical]}
            b,c='B_replaced','C_replaced'
        else:
            groups={'all':t,'unique':t[t.unique],'strict':t[t.strict],'unique_strict':t[t.unique&t.strict],'unique_strict_clear':t[t.unique&t.strict&t.clear]}
            b,c='replaced','std_replaced'
        for key,g in groups.items():
            arr=g[[b,c]].values
            rng=np.random.default_rng(20261213)
            draw=np.vstack([arr[rng.integers(0,len(g),size=(100,len(g)))].mean(axis=1) for _ in range(100)])
            res=dict(source=label,group=key,n=len(g),changed_before=int(sum(arr[:,0]>0)),changed_after=int(sum(arr[:,1]>0)))
            for tag,values,samples in [('before',arr[:,0],draw[:,0]),('after',arr[:,1],draw[:,1]),('difference',arr[:,0]-arr[:,1],draw[:,0]-draw[:,1])]:
                res[tag+'_sum']=int(values.sum());res[tag+'_mean']=values.mean()
                res[tag+'_lo'],res[tag+'_hi']=np.quantile(samples,[.025,.975])
            out.append(res)
    pd.DataFrame(out).to_csv(R/'original_sensitivity.csv',index=False)
if __name__=='__main__':main()
