"""Apply the frozen decisions to the scaffold-defined subsets with no changes in membership or ranking."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np, pandas as pd
from pathlib import Path
B=Path(__file__).resolve().parent
keys=['series','assay','query']
r=pd.read_csv(B/'scores.csv').query("selection=='primary'")
p=pd.read_csv(B.parent/'policy/lists.csv.gz').query('eligible==1')
edge=pd.read_csv(B.parent/'edge/lists.csv.gz')
j=p.merge(edge[keys+['side','hit','first_hit_rank','clear_decision']],on=keys+['side'],validate='1:1')
assert len(p)==len(j) and j.hit.eq(j.hybrid).all()
v=j.merge(r[keys+['novel','strict','clean','panel_new','far','novgeneric','novtarget','remaining','novel_remaining','strict_remaining','fullkey']],on=keys,validate='m:1')
assert len(v)==2*len(r)
v['all']=True
def compare(z,name,ref):
 a=z.assign(gain=z[name].gt(z[ref]),loss=z[name].lt(z[ref])).groupby('assay').agg(n=('query','size'),g=('gain','sum'),l=('loss','sum'))
 m=len(a);events=a.g-a.l;diff=100*events.sum()/a.n.sum()
 w=np.random.default_rng(20261216).multinomial(m,[1/m]*m,size=10000)
 pp=100*(w@events.to_numpy())/(w@a.n.to_numpy())
 lo,hi=np.quantile(pp,[.025,.975])
 omit=(events.sum()-events)/(a.n.sum()-a.n)*100
 return dict(method=name,reference=ref,lists=len(z),queries=len(z)//2,panels=m,start=int(z[ref].sum()),end=int(z[name].sum()),gains=int(a.g.sum()),losses=int(a.l.sum()),net=int(events.sum()),net_pp=diff,lo=lo,hi=hi,macro_pp=100*(events/a.n).mean(),changed_panels=(a.g+a.l).gt(0).sum(),min_omit=omit.min(),max_omit=omit.max())
rows=[]
for s,t in v.groupby('series'):
 for b in ['all','novel','strict','clean','panel_new','far','novgeneric','novtarget','remaining','novel_remaining','strict_remaining','fullkey']:
  x=t[t[b]]
  if not len(x):continue
  for m,ref in [('adaptive','base'),('hybrid','base'),('adaptive','hybrid')]:rows.append(dict(series=s,subset=b,**compare(x,m,ref)))
out=pd.DataFrame(rows)
out.to_csv(B/'policy_subsets.csv',index=False,float_format='%.9g')
print(out.query("series=='patent' and subset in ['novel','strict','panel_new']")[['subset','method','reference','lists','start','end','gains','losses','net_pp','lo','hi','changed_panels']].round(2).to_string(index=False))
# The two directions are paired. Distinguish successes shared by the two full top tens from those with different hit IDs.
rows=[]
for s,q in j.groupby('series'):
 a=q[q.side=='P'].set_index(keys);c=q[q.side=='C'].set_index(keys).loc[a.index]
 for k,x in a.iterrows():
  y=c.loc[k]
  P=set(str(x.base_hits).split('|')) if x.base else set();C=set(str(y.base_hits).split('|')) if y.base else set()
  assert bool(P)==x.base and bool(C)==y.base
  state='shared_hit' if P&C else 'different_hits' if P and C else 'one_hit_list' if P or C else 'neither'
  rows.append(dict(series=s,assay=k[1],query=k[2],state=state,shared=len(P&C),union=len(P|C),P=x.base,C=y.base,hybrid=x.hybrid+y.hybrid,adaptive=x.adaptive+y.adaptive,clear=x.clear_decision and y.clear_decision))
x=pd.DataFrame(rows)
x['base']=x.P+x.C
assert (x[x.state=='shared_hit'].adaptive==2).all()
assert (x[x.state=='neither'].adaptive==0).all()
x.to_csv(B/'hit_identity.csv',index=False)
tab=x.groupby(['series','state']).agg(queries=('query','size'),panels=('assay','nunique'),base=('base','sum'),hybrid=('hybrid','sum'),adaptive=('adaptive','sum')).reset_index()
tab.to_csv(B/'hit_counts.csv',index=False)
print(tab.query("series in ['heldout','patent']").to_string(index=False))
