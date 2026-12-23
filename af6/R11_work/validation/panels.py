"""Assemble self-contained assay summaries from Additional files 2, 4 and 6."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
B=Path(__file__).resolve().parent
d=B.parent.parent
a2=Path(os.getenv('AF2',d.parent/'af2'));a4=Path(os.getenv('AF4',d.parent/'af4'));ext=Path(os.getenv('EXT',d/'R10_work'))
E=a2/'external/evidence'
ref=pd.read_csv(E/'prior_accessions.csv').set_index('chembl_id').accession
summaries=[]
def add(s,descr,q,aq,z):
 assert not descr.assay.duplicated().any()
 for r in descr.itertuples():
  g=q[q.assay==r.assay];u=g[g.unique_first==1];v=u[(u.fp_changed==1)&(u.available==1)]
  t=aq[aq.assay==r.assay];m=t[t.available.eq(1)&t['diff'].eq(1)]
  rows=z[z.assay==r.assay]
  assert len(rows) and len(g)==(rows.nM<=1000).sum()
  assert u.switch.sum()==v.switch.sum()
  y=dict(series=s,assay=r.assay,accession=r.accession,name=r.label,endpoint=r.endpoint,registrations=len(rows),fp_changed_pool=int(rows.same_fp.eq(False).sum()),active=len(g),eligible=len(u),distinct_fp=int(u.fp_changed.sum()),changes=int(u.active_change.sum()),opportunities=int(u.available.sum()),diff_opportunity=len(v),switches=int(v.switch.sum()),Ponly=int((v.better_P>v.better_C).sum()),Conly=int((v.better_P<v.better_C).sum()),both_hit=int(((v.better_P==1)&(v.better_C==1)).sum()),any_opportunityP=int(u.better_P.sum()),any_opportunityC=int(u.better_C.sum()),model_covered=len(t),paired_models=len(m))
  for name in ['ECFP4','ChemBERTa','MoLFormer']:
   y[name+'_hits']=int(m[name+'_hitP'].sum()+m[name+'_hitC'].sum())
  summaries.append(y)
aq=pd.read_csv(a4/'run/queries.csv.gz')
for s,w in [('initial',a2/'results'),('additional',a2/'results/repeat'),('patent',E)]:
 q=pd.read_csv(E/(s+'_rankings.csv.gz'))
 if s=='patent':
  desc=pd.read_csv(E/'panel_descriptors.csv').rename(columns={'panel':'assay','target':'label','uniprot':'accession'})
  z=pd.read_csv(E/'patent_structures.csv.gz')
 else:
  desc=pd.read_csv(w/'assay_selection.csv').query('selected').rename(columns={'target_name':'label'});desc['accession']=desc.target.map(ref)
  z=pd.read_csv(w/'structures.csv').query('reason=="kept"')
 add(s,desc,q,aq[aq.series==s],z)
allx=pd.read_csv(ext/'metrics/run/queries.csv.gz')
for tag in ['temporal','heldout']:
 x=allx[allx.cohort==tag].copy()
 for f,t in [('unique_first','primary'),('fp_changed','ECFP4_diff'),('active_change','ECFP4_changed'),('better_C','ECFP4_hitC'),('better_P','ECFP4_hitP'),('switch','ECFP4_switch')]:x[f]=x[t]
 desc=pd.read_csv(ext/'output/panel_descriptors.csv').query('cohort==@tag').rename(columns={'panel':'assay','target':'label','uniprot':'accession'})
 add(tag,desc,x,x[x.omit==0],pd.read_csv(ext/'output/patent_structures.csv.gz'))
a=pd.DataFrame(summaries)
assert not a.empty and a.assay.is_unique and a.accession.notna().all()
assert a['changes'].le(a.eligible).all()
assert a.switches.le(a['changes']).all()
assert a.paired_models.le(a.model_covered).all()
a['unseen']=~a.accession.isin(ref.values)
a['flag']=a.accession.eq('Q01538')|a.assay.str.contains('_13043_1_')
a.to_csv(B/'panels.csv',index=False)
print(a.groupby(['series','unseen'])[['eligible','changes','switches','diff_opportunity','paired_models']].sum())
print(a[a.eligible.eq(0)][['assay','name','accession']])

