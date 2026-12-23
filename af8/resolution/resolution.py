"""Panel sensitivity to recorded potency diversity. All data come from the supplied archives."""
from pathlib import Path
import os
from zipfile import ZipFile
import numpy as np
import pandas as pd

B=Path(__file__).resolve().parent
D=Path(os.environ['SUBMISSION'])
K=['assay','query']
MODELS=['ECFP4','ChemBERTa','MoLFormer']
R6='R10_work/metrics/run/'
NBOOT=10000
SEED=20261214

def read(n,member):
    with ZipFile(D/f'Additional_file_{n}.zip') as z:
        with z.open(member) as handle:
            return pd.read_csv(handle,compression='gzip' if member.endswith('.gz') else None,low_memory=False)

def save(data,name):
    data.to_csv(B/name,index=False,float_format='%.12g',lineterminator='\n')

def inputs(s):
    if s=='patent':
        records=read(2,'external/evidence/patent_structures.csv.gz')
        q=read(2,'external/evidence/patent_rankings.csv.gz').rename(columns={'better_P':'hit_p','better_C':'hit_c'})
        m=read(4,'run/queries.csv.gz').query("series=='patent'").copy()
        h=read(4,'decision/run/lists.csv.gz').query("series=='patent' and k==10 and method=='OtherForm'").copy()
    else:
        records=read(6,R6+'records.csv').query("cohort=='heldout'").copy()
        m=read(6,R6+'queries.csv.gz').query("cohort=='heldout'").copy()
        q=m.rename(columns={'compound':'query','ECFP4_u':'unique_first','ECFP4_diff':'fp_changed',
            'ECFP4_changed':'active_change','ECFP4_switch':'switch','ECFP4_hitP':'hit_p','ECFP4_hitC':'hit_c'})
        h=read(6,R6+'lists.csv.gz').query("cohort=='heldout' and k==10 and method=='OtherForm'").copy()
        assert (m.model_eligible.eq(1)==(m['diff'].eq(1)&m.available.eq(1))).all()
        assert (q.primary==q.unique_first).all()
    records=records.drop(columns=['query'],errors='ignore').rename(columns={'compound':'query'})
    m=m.rename(columns={'compound':'query'})
    q=q[K+['unique_first','fp_changed','available','active_change','switch','hit_p','hit_c']].copy()
    assert not records.duplicated(K).any() and records.nM.notna().all() and records.nM.gt(0).all()
    assert not q.duplicated(K).any() and not m.duplicated(K).any()
    assert q.set_index(K).sort_index().index.equals(records[records.nM.le(1000)].set_index(K).sort_index().index)
    assert (q.switch==q.hit_p.ne(q.hit_c)).all()
    assert (q.switch<=q.available*q.fp_changed).all()
    # Allow partial panel coverage in the patent model archive.
    assert set(m.assay)<=set(q.assay)
    if s!='patent': assert set(q.assay)==set(m.assay)
    shared=q.merge(m,on=K,validate='1:1',suffixes=('','_archive'))
    assert len(shared)==len(m)
    for c,a in [('unique_first','ECFP4_u'),('fp_changed','ECFP4_diff'),('available','available_archive'),
                ('active_change','ECFP4_changed'),('hit_p','ECFP4_hitP'),('hit_c','ECFP4_hitC')]:
        assert (shared[c]==shared[a]).all(),(c,a)
    # Optional independent rank reconstruction in the sibling directory.
    edge=B.parent/'edge'/'features.csv.gz'
    if edge.is_file():
        f=pd.read_csv(edge)
        check=f.loc[f.series.eq(s),q.columns]
        pd.testing.assert_frame_equal(check.set_index(K).sort_index(),q.set_index(K).sort_index(),check_dtype=False)
    return records,q,m,h

def by_panel(s):
    r,q,m,h=inputs(s)
    t=r.groupby('assay').agg(registrations=('nM','size'),distinct_nM=('nM','nunique'),endpoint=('endpoint','first'),
        target=('target','first'),accession=('uniprot','first'))
    t['distinct_fraction']=t.distinct_nM/t.registrations
    t['active_registrations']=q.groupby('assay').size()
    t['model_archive_queries']=m.groupby('assay').size()
    u=q[q.unique_first.eq(1)].copy()
    i=u[u.fp_changed.eq(1)&u.available.eq(1)].copy()
    m=m[m['diff'].eq(1)&m.available.eq(1)].copy()
    assert not h.duplicated(K+['side']).any()
    assert set(h.side)=={'C','P'}
    assert len(h)==2*len(m)
    assert (h.groupby(K).size()==2).all()
    h=h.merge(i[K],on=K,validate='m:1')
    assert len(h)==2*len(i)
    t=t.join(u.groupby('assay').agg(primary=('query','size'),active_changes=('active_change','sum'),switches=('switch','sum'),
        fp_changed=('fp_changed','sum'),available_primary=('available','sum')))
    t=t.join(i.groupby('assay').agg(informative=('query','size'),informative_active_changes=('active_change','sum'),
        informative_switches=('switch','sum')))
    t=t.join(h.groupby('assay').agg(hybrid_gains=('gain','sum'),hybrid_losses=('loss','sum')))
    for method in MODELS:
        col=method+'_misses'
        m[col]=2-m[method+'_hitP']-m[method+'_hitC']
        assert m[col].isin([0,1,2]).all()
    assert not i.merge(m[K],on=K,how='left',indicator=True)._merge.ne('both').any()
    assert i.set_index(K).sort_index().index.equals(m[m.ECFP4_u.eq(1)].set_index(K).sort_index().index)
    for prefix,cohort in [('',m),('info_',m[m.ECFP4_u.eq(1)])]:
        t[prefix+'model_pairs']=cohort.groupby('assay').size()
        for method in MODELS:
            col=method+'_misses'
            t[prefix+col]=cohort.groupby('assay')[col].sum()
    for c in t.columns:
        if c not in {'endpoint','accession','target','distinct_fraction'}:
            t[c]=t[c].fillna(0).astype(int)
    assert t.primary.gt(0).all() and (t.switches==t.informative_switches).all()
    t['flagged_below25']=((4*t.distinct_nM<t.registrations)&t.informative.gt(0)).astype(int)
    t.insert(0,'series',s)
    return t.reset_index()

def filters(t):
    yield 'all_panels','all',t
    for cutoff in [10,25,50]:
        yield 'all_panels',f'fraction_ge_{cutoff}pct',t[t.distinct_nM*100>=cutoff*t.registrations]
    yield 'all_panels','distinct_gt_10',t[t.distinct_nM.gt(10)]
    yield 'targeted_deletion','drop_only_flagged',t[t.flagged_below25.eq(0)]
    info=t[t.informative.gt(0)]
    yield 'informative_panels','before_deletion',info
    yield 'informative_panels','fraction_ge_25pct',info[info.flagged_below25.eq(0)]

def rate(a,b):
    return 100*a/b if b else np.nan

def weights(n):
    return np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=NBOOT)

def summarise(s,scope,rule,t,base_n,intervals,query_ci):
    row=dict(series=s,scope=scope,rule=rule,starting_panels=base_n,retained_panels=len(t),
             removed_panels=base_n-len(t),active_change_panels=t.active_changes.gt(0).sum(),
             switch_panels=t.switches.gt(0).sum(),informative_panels=t.informative.gt(0).sum(),
             model_panels=t.model_pairs.gt(0).sum())
    for name in ['registrations','active_registrations','primary','active_changes','switches','fp_changed',
                'available_primary','informative','informative_active_changes','informative_switches','hybrid_gains','hybrid_losses']:
        row[name]=t[name].sum()
    for label,num,den in [('active_change_pct','active_changes','primary'),('switch_pct','switches','primary'),
        ('switch_given_opportunity_pct','switches','available_primary'),
        ('informative_switch_pct','informative_switches','informative'),
        ('informative_active_change_pct','informative_active_changes','informative')]:
        row[label]=rate(row[num],row[den])
        subset=t[t[den].gt(0)]
        w=weights(len(subset))
        sampled=100*(w@subset[num].to_numpy())/(w@subset[den].to_numpy())
        lo,hi=np.percentile(sampled,[2.5,97.5])
        query_ci.append(dict(series=s,scope=scope,rule=rule,panels=len(subset),queries=row[den],outcome=label,
                             estimate=row[label],lo=lo,hi=hi))
    for prefix in ['','info_']:
        den=prefix+'model_pairs'
        row[den]=t[den].sum()
        row[prefix+'lists']=2*row[den]
        for method in MODELS:
            name=prefix+method
            row[name+'_misses']=t[name+'_misses'].sum()
            row[name+'_miss_pct']=rate(row[name+'_misses'],row[prefix+'lists'])
            if method!='ECFP4':
                row[name+'_minus_ECFP4_pp']=row[name+'_miss_pct']-row[prefix+'ECFP4_miss_pct']
    # Paired resampling of whole model-contributing panels for the original model denominator.
    tc=t[t.model_pairs.gt(0)]
    a=tc[['model_pairs']+[x+'_misses' for x in MODELS]].to_numpy(dtype=float)
    count=weights(len(a))
    boot=count@a
    rates=50*boot[:,1:]/boot[:,0,None]
    for j,method in enumerate(MODELS):
        for outcome,values,estimate in [('miss_pct',rates[:,j],row[method+'_miss_pct']),
                ('minus_ECFP4_pp',rates[:,j]-rates[:,0],row[method+'_miss_pct']-row['ECFP4_miss_pct'])]:
            if j==0 and outcome=='minus_ECFP4_pp':continue
            lo,hi=np.percentile(values,[2.5,97.5])
            intervals.append(dict(series=s,scope=scope,rule=rule,panels=len(a),model_pairs=row['model_pairs'],
                method=method,outcome=outcome,estimate=estimate,lo=lo,hi=hi))
    return row

def main():
    panels=[];rows=[];intervals=[]
    query_ci=[]
    for s in ['patent','heldout']:
        t=by_panel(s)
        panels.append(t)
        for scope,rule,v in filters(t):
            b=int(t.informative.gt(0).sum()) if scope=='informative_panels' else len(t)
            rows.append(summarise(s,scope,rule,v,b,intervals,query_ci))
    p=pd.concat(panels,ignore_index=True)
    result=pd.DataFrame(rows)
    flagged=p[p.flagged_below25.eq(1)]
    reference=result[result.rule.eq('all')].set_index('series').sort_index()
    totals=p.groupby('series')[['registrations','primary','switches','model_pairs']].sum()
    assert reference[totals.columns].eq(totals).all().all()
    assert (result.removed_panels+result.retained_panels==result.starting_panels).all()
    save(pd.DataFrame(query_ci),'query_intervals.csv')
    save(p,'panels.csv')
    save(flagged,'flagged_panels.csv')
    save(result,'sensitivity.csv')
    save(pd.DataFrame(intervals),'model_intervals.csv')
    print(result[['series','scope','rule','retained_panels','primary','active_changes','switches','informative','model_pairs',
        'ECFP4_miss_pct','ChemBERTa_miss_pct','MoLFormer_miss_pct']].round(2).to_string(index=False))

if __name__=='__main__':main()
