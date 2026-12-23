"""Post hoc sensitivity. Compare the best recorded value before and after each 10-place decision."""
from pathlib import Path
from decimal import Decimal as D
import pandas as pd
b=Path(__file__).resolve().parent
k=['series','assay','query']
p=pd.read_csv(b.parent/'policy/lists.csv.gz').query('eligible==1')
e=pd.read_csv(b.parent/'edge/lists.csv.gz')
t=p.merge(e[k+['side','before_ids','before_nM']],on=k+['side'],validate='1:1')
assert len(t)==len(p) and t.before_ids.eq(t.base_ids).all()
q=pd.read_csv(b/'scores.csv').query("selection=='primary'")
t=t.merge(q[k+['novel','strict','remaining','novel_remaining','clean']],on=k,validate='m:1',how='left')
def num(s):return list(map(D,s.split('|')))
rows=[]
for key,g in t.groupby(k):
 assert len(g)==2
 values={}
 for r in g.itertuples():
  for j,v in zip(r.before_ids.split('|'),num(r.before_nM)):
   assert values.setdefault(j,v)==v
 for r in g.itertuples():
  best=lambda s:min(values[j] for j in s.split('|'))
  start=best(r.base_ids)
  for policy in ['hybrid','adaptive']:
   end=best(getattr(r,policy+'_ids'))
   stable=r.base==getattr(r,policy)
   rows.append(dict(series=r.series,assay=r.assay,query=r.query,side=r.side,policy=policy,novel=r.novel,strict=r.strict,remaining=r.remaining,novel_remaining=r.novel_remaining,clean=r.clean,start=start,end=end,best_in_union=min(values.values()),better=int(end<start),worse=int(end>start),tied=int(end==start),miss_union=int(end>min(values.values())),worse_still_hit=int(end>start and stable and r.base),better_still_hit=int(end<start and stable and r.base),both_success=int(r.base and getattr(r,policy)),better_same=int(end<start and stable),worse_same=int(end>start and stable),worse_2x=int(end>=start*2),better_2x=int(end*2<=start)))
t=pd.DataFrame(rows);t['all']=True
t.to_csv(b/'best_values.csv.gz',index=False,compression={'method':'gzip','mtime':0})
s=[]
for (group,pol),g in t.groupby(['series','policy']):
 for subset in ['all','novel','strict','remaining','novel_remaining','clean']:
  z=g[g[subset]==True]
  if z.empty: continue
  s.append(dict(series=group,policy=pol,subset=subset,lists=len(z),**z.loc[:,'better':'better_2x'].sum().to_dict()))
r=pd.DataFrame(s);r.to_csv(b/'retention.csv',index=False)
assert (r.better+r.worse+r.tied==r.lists).all()
print(r.query("series in ['patent','heldout'] and subset in ['all','novel_remaining']").to_string(index=False))
