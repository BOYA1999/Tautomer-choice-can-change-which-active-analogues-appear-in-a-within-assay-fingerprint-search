"""Two top-ten rankings in, exactly ten distinct registration IDs out.
All data are read from the original, unmodified submission archives.
"""
import os
import zipfile
from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import pandas as pd

B = Path(__file__).resolve().parent
D = Path(os.environ['SUBMISSION'])
SEED = 20261216
NBOOT = 10000
SERIES = ['initial', 'additional', 'patent', 'heldout', 'extension']
ARCH = {n:D/f'Additional_file_{n}.zip' for n in [2,4,6]}
KEY = ['series', 'assay', 'query', 'side']
COHORT = dict(heldout='R10_work/metrics/run/', extension='R11_work/extension/run/')
STRUCT = dict(initial='results/structures.csv', additional='results/repeat/structures.csv',
              patent='external/evidence/patent_structures.csv.gz',
              heldout='R10_work/output/patent_structures.csv.gz',
              extension='R11_work/extension/output/patent_structures.csv.gz')

def table(n, filename, **kwargs):
    with zipfile.ZipFile(ARCH[n]) as z, z.open(filename) as f:
        return pd.read_csv(f, compression='gzip' if filename.endswith('.gz') else None, **kwargs)

def save(df,filename):
    kwargs={'compression':dict(method='gzip',mtime=0,compresslevel=5)} if filename.endswith('.gz') else {}
    df.to_csv(B/filename,index=False,float_format='%.10g',lineterminator='\n',**kwargs)

def select(start, other):
    """Rank-only decision. Neither potency nor any outcome is an argument."""
    A, C=set(start),set(other)
    assert len(start)==len(other)==len(A)==len(C)==10
    common=A & C
    free=10-len(common)
    contenders=sorted((rank,priority,cid) for priority,seq in enumerate((start,other))
                      for rank,cid in enumerate(seq,1) if cid not in common)
    assert len(contenders)==2*free
    chosen=common | {z[2] for z in contenders[:free]}
    adaptive=[z for z in start if z in chosen]+[z for z in other if z in chosen-A]
    hybrid=start[:8]+[z for z in other if z not in start[:8]][:2]
    assert len(set(hybrid))==len(set(adaptive))==10 and common<=set(adaptive)
    if not free:
        assert adaptive==start and set(hybrid)==A
    equal_rank=int(free>0 and contenders[free-1][0]==contenders[free][0])
    return adaptive,hybrid,free,equal_rank

def rank_rows(series):
    if series not in COHORT:
        x=table(2,'external/evidence/'+series+'_rankings.csv.gz')
    else:
        root=COHORT[series]
        x=table(6,root+'rankings.csv.gz').query("cohort==@series and method=='ECFP4'").copy()
        x['available']=(x.opportunities>0).astype(int)
        x['fp_changed']=x.vector_changed
        x['set']='E'
        for side in ['P','C']:
            x['better_'+side]=x[side+'_tenfold_ids'].notna().astype(int)
        x['switch']=(x.better_P!=x.better_C).astype(int)
        y=table(6,root+'queries.csv.gz').query("cohort==@series").rename(columns={'compound':'query'})
        cols={'unique_first':'primary','clear10':'ECFP4_clear','fp_changed':'ECFP4_diff','available':'available',
              'switch':'ECFP4_switch','better_P':'ECFP4_hitP','better_C':'ECFP4_hitC'}
        pairs=['assay','query']
        left=x.set_index(pairs).sort_index()
        right=y.set_index(pairs).sort_index()
        assert left.index.equals(right.index)
        for a,b in cols.items():
            assert (left[a]==right[b]).all(),(a,b)
    cols=['assay','query','set','query_nM','unique_first','clear10','fp_changed','available','better_P','better_C','switch','P_ids','C_ids']
    x=x[cols].copy()
    assert not x.duplicated(['assay','query']).any()
    assert x.unique_first.isin([0,1]).all() and x.fp_changed.isin([0,1]).all() and x.available.isin([0,1]).all()
    return x

def structure_rows(series):
    z=table(6 if series in COHORT else 2,STRUCT[series])
    if 'reason' in z: z=z[z.reason=='kept']
    if series in COHORT and 'cohort' in z: z=z[z.cohort==series]
    assert not z.duplicated(['assay','compound']).any()
    return z

def original_fixed(series):
    fields=['assay','query','side','method','k','first','base','hit','selected']
    if series not in COHORT:
        y=table(4,'decision/run/lists.csv.gz',usecols=fields+['series'])
        y=y[y.series==series]
    else:
        y=table(6,COHORT[series]+'lists.csv.gz',usecols=fields+['cohort'])
        y=y[y.cohort==series].assign(series=series)
    return y[(y.method=='OtherForm') & (y.k==10)][KEY+['first','base','hit','selected']].copy()

def hits(seq,potency,threshold):
    return [z for z in seq if 10*potency[z]<=threshold+1e-10]

def policy_rows(series):
    x=rank_rows(series)
    structure=structure_rows(series)
    activity={assay:dict(zip(g.compound,g.nM)) for assay,g in structure.groupby('assay')}
    data=[]
    for r in x.itertuples(index=False):
        # Earlier patent and ChEMBL rankings include reserve IDs for equal-budget extension. Only use the top ten.
        seq={'P':r.P_ids.split('|')[:10],'C':r.C_ids.split('|')[:10]}
        for side,alt in [('P','C'),('C','P')]:
            st=seq[side]
            ad,hy,free,equal=select(st,seq[alt])
            # Only now inspect assay values.
            pot=activity[r.assay]
            assert r.query not in set(ad+hy+st)
            assert abs(pot[r.query]-r.query_nM)<1e-7
            hb=hits(st,pot,r.query_nM)
            ha=hits(ad,pot,r.query_nM)
            hh=hits(hy,pot,r.query_nM)
            base,adaptive,hybrid=map(lambda y:int(bool(y)),(hb,ha,hh))
            assert base==getattr(r,'better_'+side)
            assert (not max(base,adaptive,hybrid)) or r.available
            if not r.fp_changed: assert seq['P']==seq['C'] and base==adaptive==hybrid
            row=dict(series=series,assay=r.assay,query=r.query,side=side,block=r.set,
                     base=base,adaptive=adaptive,hybrid=hybrid,
                     eligible=int(r.unique_first and r.fp_changed and r.available),
                     unique_first=int(r.unique_first),fp_changed=int(r.fp_changed),
                     available=int(r.available),clear10=int(r.clear10),switch=int(r.switch),
                     turnover=free,adaptive_swaps=len(set(ad)-set(st)),hybrid_swaps=len(set(hy)-set(st)),
                     equal_rank=equal,query_nM=r.query_nM,base_ids='|'.join(st),
                     adaptive_ids='|'.join(ad),hybrid_ids='|'.join(hy),
                     base_hits='|'.join(hb),adaptive_hits='|'.join(ha),hybrid_hits='|'.join(hh))
            data.append(row)
    g=pd.DataFrame(data)
    assert len(g)==2*len(x) and not g.duplicated(KEY).any()
    y=original_fixed(series)
    checked=y.merge(g,on=KEY,how='left',validate='one_to_one',suffixes=('_old',''))
    assert checked['hit'].eq(checked.hybrid).all() and checked.base_old.eq(checked.base).all()
    assert checked['first'].eq(checked.unique_first).all()
    assert checked.selected.eq(checked.hybrid_ids.map(lambda s:'|'.join(s.split('|')[-2:]))).all()
    assert len(checked[checked['first']==1])==int(g.eligible.sum())
    assert checked.eligible.eq(checked['first']).all()
    return g,len(checked)

def count_stats(g):
    x = dict(lists=len(g), queries=len(g.drop_duplicates(['assay','query'])), panels=g.assay.nunique(),
             base=int(g.base.sum()), adaptive=int(g.adaptive.sum()), hybrid=int(g.hybrid.sum()),
             adaptive_changed=int((g.adaptive_swaps>0).sum()), hybrid_changed=int((g.hybrid_swaps>0).sum()),
             adaptive_swaps=int(g.adaptive_swaps.sum()),hybrid_swaps=int(g.hybrid_swaps.sum()),
             equal_rank_lists=int(g.equal_rank.sum()))
    for a,b in [('adaptive','base'), ('hybrid','base'), ('adaptive','hybrid')]:
        k=a+'_vs_'+b
        x[k+'_gain']=int((g[a]>g[b]).sum())
        x[k+'_loss']=int((g[a]<g[b]).sum())
        x[k+'_net']=x[a]-x[b]
        x[k+'_pp']=100*(x[a]-x[b])/x['lists']
        assert x[k+'_gain']-x[k+'_loss']==x[k+'_net']
    for method in ['base','adaptive','hybrid']:
        x[method+'_pct']=100*x[method]/x['lists']
    return x

def summarize(g,label,panel_table,omissions):
    if g.empty: return None
    series=g.series.iloc[0]
    p=pd.DataFrame([dict(series=series,cohort=label,assay=aid,block=t.block.iloc[0],**count_stats(t))
                    for aid,t in g.groupby('assay',sort=True)])
    assert (g.groupby('assay').block.nunique()==1).all()
    panel_table.extend(p.to_dict('records'))
    ans=dict(series=series,cohort=label,**count_stats(g))
    ans['max_assay']=p.sort_values(['lists','assay'],ascending=[False,True]).iloc[0].assay
    ans['max_assay_lists']=int(p.lists.max())
    ans['few_panels']=int(len(p)<10)
    comparisons=['adaptive_vs_base','hybrid_vs_base','adaptive_vs_hybrid']
    cols=['lists','base','adaptive','hybrid']+[k+'_net' for k in comparisons]
    for c in comparisons:
        ans[c+'_informative_panels']=int(((p[c+'_gain']+p[c+'_loss'])>0).sum())
        ans[c+'_positive_panels']=int((p[c+'_net']>0).sum())
        ans[c+'_negative_panels']=int((p[c+'_net']<0).sum())
        ans[c+'_macro_pp']=p[c+'_pp'].mean()
    for a in ['base','adaptive','hybrid']:
        ans[a+'_macro_pct']=p[a+'_pct'].mean()
    if len(p)>1:
        o=p[['series','cohort','assay']].copy()
        for col in cols:
            o[col]=ans[col]-p[col]
        for c in comparisons:
            key=c+'_pp'
            o[key]=100*o[c+'_net']/o.lists
            ans[c+'_omit_max_assay_pp']=o.loc[o.assay==ans['max_assay'],key].iloc[0]
            ans[c+'_loo_low_pp']=o[key].min()
            ans[c+'_loo_high_pp']=o[key].max()
        omissions.extend(o.to_dict('records'))
    # Resample each assay with all its queries and both starting orientations together.
    rng=np.random.default_rng(SEED)
    boot=np.zeros((NBOOT,len(cols)),dtype=float)
    variable=False
    for _,block in p.groupby('block',sort=True):
        size=len(block)
        if size>1:variable=True
        counts=rng.multinomial(size,np.ones(size)/size,size=NBOOT)
        boot+=counts @ block[cols].values
    for j,c in enumerate(cols[1:],1):
        values=100*boot[:,j]/boot[:,0]
        name=c[:-4]+'_pp' if c.endswith('_net') else c+'_pct'
        lower,upper=np.quantile(values,[0.025,0.975]) if variable else (np.nan,np.nan)
        ans[name+'_lo']=lower
        ans[name+'_hi']=upper
        ans[name+'_constant']=int(np.ptp(values)<1e-10)
    return ans

def aggregate(frames):
    summaries=[]; panels=[]; leave=[]
    for s,g in frames:
        pr=g.eligible.eq(1)
        filters={
          'primary':pr,
          'primary_parent':pr & g.side.eq('P'),
          'primary_canonical':pr & g.side.eq('C'),
          'primary_clear10':pr & g.clear10.eq(1),
          'primary_no_equal_rank':pr & g.equal_rank.eq(0),
          'changed_opportunity':g.fp_changed.eq(1)&g.available.eq(1),
          'all_unique':g.unique_first.eq(1),
          'all_active':g.base.notna(),
        }
        for label,mask in filters.items():
            report=summarize(g[mask],label,panels,leave)
            if report is not None:summaries.append(report)
    return pd.DataFrame(summaries),pd.DataFrame(panels),pd.DataFrame(leave)

def run():
    with zipfile.ZipFile(D/'Additional_file_8.zip') as archive:
        plan=archive.read('policy/plan.md')
        checks=archive.read('SHA256SUMS.txt').decode('utf-8-sig').splitlines()
        PLAN,=[line.split()[0] for line in checks if line.endswith('  policy/plan.md')]
    assert hashlib.sha256(plan).hexdigest()==PLAN
    provenance=dict(input_sha256={z.name:hashlib.sha256(z.read_bytes()).hexdigest() for z in ARCH.values()},
                    plan_sha256=PLAN,seed=SEED,bootstrap_draws=NBOOT,python=platform.python_version(),
                    numpy=np.__version__,pandas=pd.__version__,archive_checks={})
    split=[]
    for s in SERIES:
        g,checked=policy_rows(s)
        provenance['archive_checks'][s]=dict(active=int(len(g)//2),eligible=int(g.eligible.sum()//2),
            verified_fixed_lists=checked,identical_fp=int((g.fp_changed==0).sum()//2))
        split.append((s,g))
    f=pd.concat([x for s,x in split],ignore_index=True)
    assert not f.duplicated(KEY).any()
    assert len(f)==2*len(f.drop_duplicates(KEY[:-1])) and f.groupby(KEY[:-1]).eligible.nunique().eq(1).all()
    save(f,'lists.csv.gz')
    save(f[(f.eligible==1)&((f.base!=f.adaptive)|(f.base!=f.hybrid))],'changes.csv')
    summary,panels,leave=aggregate(split)
    save(summary,'summary.csv')
    save(panels,'per_panel.csv')
    save(leave,'leave_one_out.csv')
    (B/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n', encoding='utf-8')
    cols=['series','panels','lists','base','adaptive','hybrid','adaptive_vs_base_gain','adaptive_vs_base_loss',
          'adaptive_vs_base_pp','adaptive_vs_base_pp_lo','adaptive_vs_base_pp_hi','adaptive_vs_base_macro_pp','adaptive_vs_base_omit_max_assay_pp']
    print(summary.query("cohort=='primary'")[cols].round(4).to_string(index=False))
if __name__=='__main__':
    run()
