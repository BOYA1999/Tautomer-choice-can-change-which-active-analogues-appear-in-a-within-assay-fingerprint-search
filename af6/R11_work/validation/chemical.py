"""A post hoc, label-free check on one part of the local collection. The search index is unchanged."""
import pandas as pd, numpy as np, os
from pathlib import Path
from scipy.stats import rankdata
B=Path(__file__).resolve().parent
a2=Path(os.getenv('AF2',B.parents[2]/'af2'))/'external/evidence'
def auc(ev,score):
 v=np.array(ev)>0;r=rankdata(score);m=v.sum();n=len(v)-m
 return (r[v].sum()-m*(m+1)/2)/(m*n) if n*m else np.nan
def prepare():
 p=pd.read_csv(B/'panels.csv').query("unseen and series=='patent'")
 s=pd.read_csv(a2/'patent_structures.csv.gz').rename(columns={'compound':'query'})
 q=pd.read_csv(a2/'patent_rankings.csv.gz').query('unique_first==1')
 t=s.loc[s.assay.isin(p.assay),['assay','uniprot','query','same_fp']].merge(q[['assay','query','active_change','switch','unique_first']],how='left',on=['assay','query'],validate='1:1').fillna(0)
 assert len(t)==p.registrations.sum() and t.active_change.sum()==p.changes.sum() and t['switch'].sum()==p.switches.sum()
 t.sort_values(['uniprot','query']).to_csv(B/'chemical_input.csv.gz',index=False,compression={'method':'gzip','mtime':0})
if not (B/'chemical_input.csv.gz').exists() or os.getenv('AF2'):prepare()
t=pd.read_csv(B/'chemical_input.csv.gz')
M=pd.read_csv(B/'matches.csv').query("test=='novel'")
groups=[(a,g['query'].values,g[['unique_first','active_change','switch']].values.astype(int),~g.same_fp.values) for a,g in t.groupby('uniprot')]
rng=np.random.default_rng(20261216)
rows=[]
for repeat in range(200):
 d=[]
 for a,ids,x,fp in groups:
  sample=np.sort(rng.choice(len(x),20,replace=False))
  n,y,z=x.sum(0)-x[sample].sum(0)
  d.append([a,n,y,z,int(fp[sample].sum()),'|'.join(ids[sample])])
 u=pd.DataFrame(d,columns=['accession','remaining','change','flip','fp20','sample'])
 if repeat==0:u.to_csv(B/'draw01.csv',index=False)
 for mode,v in [('all',u)]+[(k,u.merge(g[g.source_n>0],on='accession')) for k,g in M.groupby('match') if len(g[g.source_n>0])>=20]:
  v=v[v.remaining>0]
  for outcome in ['change','flip']:
   y=v[outcome]>0;w=v.fp20>0
   rows.append([repeat,mode,outcome,len(v),int(y.sum()),int(w.sum()),int((y&w).sum()),auc(y,v.fp20),auc(y,v['pred_active_pct' if outcome=='change' else 'pred_flip_pct']) if mode!='all' else np.nan])
r=pd.DataFrame(rows,columns=['draw','mode','outcome','panels','events','flagged','flagged_events','chemical_auc','target_auc'])
r.to_csv(B/'resampling.csv',index=False,float_format='%.8f')
g=r.groupby(['outcome','mode'])[['panels','events','flagged','flagged_events','chemical_auc','target_auc']].quantile([.025,.50,.975])
g.to_csv(B/'stability.csv',float_format='%.8f')
print(g.loc['change'].round(3).to_string())
print(r[r.draw.eq(0)&r['mode'].eq('all')].to_string(index=False))
