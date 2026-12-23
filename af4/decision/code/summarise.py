"""Paired panel bootstrap. Query weights are equal within each analysis population."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np,pandas as pd
from pathlib import Path
import argparse
from threadpoolctl import threadpool_limits
def save(t,p):t.to_csv(p,index=False,lineterminator='\n',float_format='%.11g')
def intervals(s,variables,den):
    t=s.groupby(['block','assay'],sort=True)[[den]+variables].sum()
    n=len(t);total=t.sum().to_numpy()
    estimate=total[1:]/total[0]
    res={}
    if n>1:
        rng=np.random.default_rng(20261214)
        draw=np.zeros((10000,len(total)))
        for _,g in t.groupby(level=0):
            draw+=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=len(draw))@g.to_numpy()
        with np.errstate(invalid='ignore',divide='ignore'):
            z=draw[:,1:]/draw[:,[0]]
            loo=total-t.to_numpy();loo=loo[:,1:]/loo[:,[0]]
        ci=np.nanquantile(z,[.025,.975],axis=0);lo=loo.min(0);hi=loo.max(0)
    for k,name in enumerate(variables):
        res[name]=100*estimate[k]
        if n>1:
            res.update({name+'_lo':100*ci[0,k],name+'_hi':100*ci[1,k],name+'_dropmin':100*lo[k],name+'_dropmax':100*hi[k]})
    return res
def concentrations(s):
    g=s.groupby('assay')[['gain','loss','net']].sum()
    best=g.net.idxmax();worst=g.net.idxmin()
    return dict(best_assay=best,best_net=g.net.max(),worst_assay=worst,worst_net=g.net.min(),positive=int((g.net>0).sum()),negative=int((g.net<0).sum()),flat=int((g.net==0).sum()))
def run(path):
    s=pd.read_csv(path/'lists.csv.gz')
    r=pd.read_csv(path/'replacement.csv.gz')
    t=pd.read_csv(path/'chemistry.csv.gz')
    assert len(t)>0 and len(r)==12*len(t) and len(s)==len(r)*3
    assert s.groupby(['qid','method','k']).size().eq(2).all()
    assert r.groupby(['qid','model']).size().eq(2).all()
    result=[];swap=[];cls=[];within=[];checks=[]
    zz=s[s.k.eq(10)].merge(pd.read_csv(path/'edges.csv.gz'),on=['qid','method','side'],validate='one_to_one')
    zz['clear_pair']=zz.groupby(['method','qid']).clear.transform('min')
    zz['free_pair']=zz.groupby(['method','qid']).free.transform('min')
    for co in ['initial','additional','patent']:
        for scope,sub in [('all',zz[zz.series.eq(co)]),('first',zz[zz.series.eq(co)&zz['first'].eq(1)])]:
            for kind in ['no_ties','reverse','disjoint']:
                for m,g in sub.groupby('method'):
                    if kind=='no_ties':g=g[g.clear_pair.eq(1)]
                    if kind=='disjoint':g=g[g.free_pair.eq(1)]
                    if g.empty:continue
                    g=g.copy();g['N']=1
                    if kind=='reverse':
                        g['base']=g.reverse_base;g['hit']=g.reverse_hit
                    g['net']=g.hit-g.base
                    check=dict(series=co,scope=scope,test=kind,method=m,queries=len(g)//2,panels=g.assay.nunique(),n=len(g),hit=g.hit.sum(),base=g.base.sum(),gain=(g.net>0).sum(),loss=(g.net<0).sum(),net_n=g.net.sum())
                    cols=['net']
                    if kind!='reverse':
                        g['cf']=g.hit-(g.exclude if kind=='disjoint' else g.matched)
                        assert not g.cf.isna().any()
                        cols.append('cf')
                    check.update(intervals(g,cols,'N'));checks.append(check)
    save(pd.DataFrame(checks),path/'sensitivity.csv')
    for d in [r,s]:
        d['net']=d.gain-d.loss
        d['N']=1
    s['cf']=s.hit-s.matched;s['uniform']=s.hit-s.random
    s['resid']=s.mean_score-s.match_mean_score
    s['informative']=((s.matched>0)&(s.matched<1)).astype(int)
    s['sensitive']=((s.exact>0)&(s.exact<1)).astype(int)
    for level in ['finer','exact','exclude']:s['cf_'+level]=s.hit-s[level]
    t['split']=(t.ecfp4_parent!=t.ecfp4_canonical).astype(int)
    t['miss']=1-(t.ecfp4_parent+t.ecfp4_canonical)/2
    t['neither']=t.miss.eq(1).astype(int)
    t['N']=1
    focus=set(t.loc[t['first'].eq(1)&t.split.eq(1),'qid'])
    for co in ['initial','additional','patent']:
        a=s[s.series==co];b=r[r.series==co];c=t[t.series==co]
        for scope,flags in [('all',np.ones(len(c),bool)),('first',c['first'].eq(1)),('common',c.common.eq(1)),('distinct_tokens',c.collision.eq(0)),('same_key',c.same_key.eq(1)),('first_clear',c['first'].eq(1)&c.clear10.eq(1)),('first_key',c['first'].eq(1)&c.same_key.eq(1))]:
            keep=c.loc[flags,'qid']
            hh=a[a.qid.isin(keep)]
            if scope not in ['all','first']:hh=hh[hh.k.eq(10)]
            for (k,m),g in hh.groupby(['k','method']):
                tot=len(g)
                assert tot==2*len(keep)
                row=dict(series=co,scope=scope,k=k,method=m,queries=len(keep),panels=g.assay.nunique(),lists=tot,base_n=g.base.sum(),hit_n=g.hit.sum(),gain=g.gain.sum(),loss=g.loss.sum(),net_n=g.net.sum(),prefix_n=g.prefix_hit.sum(),informative=g.informative.sum(),support=g.free.sum(),equal_panel_net=100*g.groupby('assay').net.mean().mean(),matched_rate=g.matched.mean()*100,random_rate=g.random.mean()*100,obs_score=g.mean_score.mean(),expected_score=g.match_mean_score.mean(),score_absdiff=g.resid.abs().mean())
                variables=['net','cf','uniform']
                if k==10:
                    variables+=['cf_finer','cf_exact']
                    ok=g[g.free==1]
                    row['informative_exact']=g.sensitive.sum()
                    row['exclude_panels']=ok.assay.nunique()
                    row['exclude_lists']=len(ok)
                    if len(ok):row.update(intervals(ok,['cf_exclude'],'N'))
                row.update(intervals(g,variables,'N'));row.update(concentrations(g))
                result.append(row)
        for scope,idx in [('all',b.qid.notna()),('first',b['first'].eq(1)),('common',b.common.eq(1)),('switch',b.qid.isin(focus))]:
            for m,g in b[idx].groupby('model'):
                x=g[g.n_ref>0];y=g[g.n_ref==0]
                ref={k:set(st.split('|')) for k,st in zip(x.qid,x.ref_ids.astype(str))}
                recovered=sum(bool(ref.get(k,set()) & set(st.split('|'))) for k,st in zip(y.qid,y.selected_ids.fillna('')))
                row=dict(series=co,scope=scope,method=m,queries=len(g)//2,panels=g.assay.nunique(),lists=len(g),base_n=len(x),hit_n=(g.n_selected>0).sum(),gain=g.gain.sum(),loss=g.loss.sum(),net_n=g.net.sum(),gained_same_other=recovered,base_count=g.n_ref.sum(),hit_count=g.n_selected.sum(),kept=g.kept.sum(),new=g.new.sum(),dropped=g.dropped.sum(),orig_yes_still_same=(x.kept>0).sum(),orig_yes_any_but_different=((x.kept==0)&(x.n_selected>0)).sum())
                assert row['hit_n']-row['base_n']==row['net_n']
                assert row['base_count']==row['kept']+row['dropped'] and row['hit_count']==row['new']+row['kept']
                row.update(intervals(g,['net'],'N'))
                swap.append(row)
        # Include all algorithmic classes, even where little can be inferred.
        for scope,d in [('all',c),('first',c[c['first']==1]),('first_clear',c[(c['first']==1)&(c.clear10==1)]),('first_key',c[(c['first']==1)&(c.same_key==1)])]:
            for chem,g in list(d.groupby('chemistry'))+[('pooled',d)]:
                if not len(g):continue
                xx=g.groupby('assay').split.sum()
                rr=dict(series=co,scope=scope,chemistry=chem,queries=len(g),panels=len(xx),key=g.same_key.sum(),collisions=g.collision.sum(),same_ring=g.same_ring.sum(),opportunity_median=g.opportunities.median(),miss_both=g.neither.sum(),split_n=g.split.sum(),split_panels=(xx>0).sum(),peak_split=xx.max(),largest=g.assay.value_counts().max(),direction_P=g.ecfp4_parent.gt(g.ecfp4_canonical).sum(),direction_C=g.ecfp4_parent.lt(g.ecfp4_canonical).sum())
                rr.update(intervals(g,['split','miss'],'N'));cls.append(rr)
                for aid,part in g.groupby('assay'):
                    within.append(dict(series=co,scope=scope,chemistry=chem,assay=aid,n=len(part),switch=part.split.sum(),miss=part.miss.mean(),collision=part.collision.sum()))
        print(co,'complete',flush=True)
    for f,rec in [('budget',result),('exchange',swap),('structural',cls),('structural_panels',within)]:save(pd.DataFrame(rec),path/(f+'.csv'))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('path',type=Path)
    with threadpool_limits(limits=1):run(ap.parse_args().path)
