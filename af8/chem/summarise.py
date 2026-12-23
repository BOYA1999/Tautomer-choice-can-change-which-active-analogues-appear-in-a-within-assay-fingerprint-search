"""Within-assay and between-series descriptive comparisons with exploratory sensitivity analyses."""
from features import *
import numpy as np
import hashlib
def props(j,by,bit,lab,s,scope):
 # A risk difference and denominator counts on the panels where this particular contrast can be evaluated.
 plus=j[j[bit]==1];minus=j[j[bit]==0]
 stats={'series':s,'scope':scope,'outcome':by,'marker':lab,'eligible':len(j),'panels':j.assay.nunique(),'positive_n':len(plus),'positive_events':plus[by].sum(),'negative_n':len(minus),'negative_events':minus[by].sum(),'pooled_pp':100*(plus[by].mean()-minus[by].mean())}
 tab=j.groupby(['assay',bit])[by].agg(['sum','size']).unstack().reindex(columns=pd.MultiIndex.from_product([['sum','size'],[0,1]]))
 both=tab.dropna(how='any')
 stats['mixed_panels']=len(both)
 detail=[]
 if len(both):
  for k,tag in [(0,'negative'),(1,'positive')]:
   stats['mixed_'+tag+'_n']=both['size',k].sum()
   stats['mixed_'+tag+'_events']=both['sum',k].sum()
  nr=both['size',0].values; np_=both['size',1].values
  d=100*(both['sum',1].values/np_-both['sum',0].values/nr)
  wt=nr*np_/(nr+np_)
  stats.update(within_pp=np.average(d,weights=wt),panel_mean_pp=d.mean(),positive_differences=(d>0).sum(),negative_differences=(d<0).sum(),zero_differences=(d==0).sum(),max_weight_share=wt.max()/wt.sum())
  if len(d)>=2:
   loo=(np.sum(d*wt)-d*wt)/(wt.sum()-wt)
   stats.update(omit_one_min=loo.min(),omit_one_max=loo.max())
  if len(d)>=5:
   seed=int(hashlib.sha256((s+'|'+by+'|'+lab+'|'+scope).encode()).hexdigest()[:8],16)
   ix=np.random.default_rng(seed).integers(0,len(d),size=(10000,len(d)))
   lo,hi=np.quantile(((wt*d)[ix].sum(1))/wt[ix].sum(1),[.025,.975])
   stats.update(bootstrap_low=lo,bootstrap_high=hi)
  for a,delta,weight in zip(both.index,d,wt):
   detail.append(dict(series=s,scope=scope,outcome=by,marker=lab,assay=a,positive_n=int(both.loc[a,('size',1)]),positive_events=int(both.loc[a,('sum',1)]),negative_n=int(both.loc[a,('size',0)]),negative_events=int(both.loc[a,('sum',0)]),difference_pp=delta,weight=weight))
 return stats,detail
def summarize(t):
 return dict(queries=len(t),panels=t.assay.nunique(),scaffolds=t.scaffold.nunique(),generic=t.generic.nunique(),same_key=t.same_key.sum(),changes=t.active_change.sum(),switches=t.switch.sum(),switch_panels=t[t.switch==1].assay.nunique(),switch_scaffolds=t[t.switch==1].scaffold.nunique(),switch_generic=t[t.switch==1].generic.nunique(),P_only=(t.better_P>t.better_C).sum(),C_only=(t.better_P<t.better_C).sum(),both_hit=((t.better_P==1)&(t.better_C==1)).sum(),both_miss=((t.better_P==0)&(t.better_C==0)).sum(),largest_panel_n=t.groupby('assay').size().max(),max_one_panel_switches=t.groupby('assay').switch.sum().max())
def main():
 w=queries()
 x=pd.read_csv(HERE/'features.csv.gz')
 y=pd.read_csv(HERE/'centres.csv.gz')
 z=w.merge(x,on=KEY,how='inner',validate='1:1').merge(y,on=KEY,how='left',validate='1:1')
 assert len(z)==len(w)
 assert (z.centre.notna()==z.fp_changed.eq(1)).all()
 assert (z.hshift.ne('unchanged')==z.fp_changed.eq(1)).all()
 assert not z.loc[z.fp_changed.eq(0),['active_change','switch']].any().any()
 z['ring5_local']=z.centre.eq('ring_5').astype(int)
 keys=structures()[KEY+['p_key','c_key']]
 z=z.merge(keys,on=KEY,validate='1:1')
 z['same_block']=z.p_key.str[:14].eq(z.c_key.str[:14])
 groups=[];detail=[];centre=[];scaffolds=[];identity=[]
 for name in COHORTS:
  u=z[z.series.eq(name)&z.unique_first.eq(1)]
  e=u[u.fp_changed.eq(1)&u.available.eq(1)]
  for level,cols in [('all',['same_key','same_block']),('class',['hshift','same_key','same_block'])]:
   for idx,m in e.groupby(cols):
    identity.append(dict(series=name,aggregation=level,**dict(zip(cols,idx)),queries=len(m),panels=m.assay.nunique(),changes=m.active_change.sum(),switches=m.switch.sum(),clear_switches=m[m.clear10.eq(1)].switch.sum()))
  for scope,t,by,markers in [
    ('unique_first',u,'fp_changed',['n5','n6','heteroaromatic','hetero5','hetero6']),
    ('unique_first',u,'switch',['n5','n6','heteroaromatic']),
    ('informative',e,'switch',['n5','n6','arom_nn','same_key','heteroaromatic','shared_ring','hetero5','hetero6']),
    ('informative_same_key',e[e.same_key.eq(1)],'switch',['n5','n6','arom_nn']),
    ('informative_clear',e[e.clear10.eq(1)],'switch',['n5','n6','arom_nn']),
    ('aromatic_NN_5v6',e[e.arom_nn.eq(1)&e.centre.isin(['ring_5','ring_6'])],'switch',['ring5_local'])]:
   if t.empty:continue
   for var in markers:
    st,ref=props(t,by,var,var,name,scope)
    groups.append(st);detail.extend(ref)
  for level,cols in [('all',[]),('class',['hshift']),('centre',['hshift','centre'])]:
   for idx,j in (e.groupby(cols) if cols else [((),e)]):
    centre.append(dict(series=name,aggregation=level,**dict(zip(cols,idx)),**summarize(j)))
  for col in ['scaffold','generic']:
   for (assay,frame),t in e.groupby(['assay',col]):
    scaffolds.append(dict(series=name,assay=assay,frame_type=col,frame=frame,**summarize(t)))
 out=pd.DataFrame(groups);save(out,'markers.csv')
 save(pd.DataFrame(detail),'mixed_panels.csv')
 save(pd.DataFrame(centre),'classes.csv')
 save(pd.DataFrame(identity),'identity.csv')
 save(pd.DataFrame(scaffolds),'scaffolds_by_panel.csv.gz')
 print(out.query("scope=='informative' and marker in ['n5','arom_nn']")[['series','marker','positive_events','positive_n','negative_events','negative_n','pooled_pp','mixed_panels','within_pp','panel_mean_pp','bootstrap_low','bootstrap_high']].round(2).to_string(index=False))
if __name__=='__main__':main()
