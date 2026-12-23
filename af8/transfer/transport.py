"""Fit on ChEMBL only. Frozen scores for non-overlapping patent panels."""
from pathlib import Path
from zipfile import ZipFile
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import pandas as pd,numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
B=Path(__file__).resolve().parent
D=Path(os.environ['SUBMISSION'])
keys=['series','assay','query']
train=['initial','additional'];seq=train+['patent','heldout','extension']
chem=pd.read_csv(B.parent/'chem/features.csv.gz',keep_default_na=False)
regs=pd.read_csv(B.parent/'chem/registry.csv.gz',keep_default_na=False)
edge=pd.read_csv(B.parent/'edge/features.csv.gz')
with ZipFile(D/'Additional_file_6.zip') as z:
 p=pd.read_csv(z.open('R11_work/validation/panels.csv'))[['series','assay','accession']].query("series!='temporal'")
 x=pd.read_csv(z.open('R11_work/extension/output/panel_descriptors.csv')).rename(columns={'panel':'assay','uniprot':'accession'}).assign(series='extension')
 p=pd.concat([p,x[p.columns]]).drop_duplicates()
t=chem.merge(edge,on=keys,validate='1:1').merge(p,on=['series','assay'],validate='m:1')
assert len(t)==len(chem)==len(edge) and not regs.empty and not p.accession.isna().any()
t=t.merge(pd.read_csv(B/'proximity.csv'),on=keys,validate='1:1',how='left')
t['eligible']=t.unique_first.eq(1)&t.fp_changed.eq(1)&t.available.eq(1)
t['miss_C']=t.hit_p.gt(t.hit_c).astype(int);t['miss_P']=t.hit_p.lt(t.hit_c).astype(int)
assert set(t.series)==set(seq)
for col in ['novel','newgeneric','target_new','panel_new','generic_panel_new','novel_vs_ChEMBL']:
 t[col]=False
for i,s in enumerate(seq[2:],2):
 base=regs[regs.series.isin(seq[:i])]
 ref=p[p.series.isin(seq[:i])]
 assert not set(ref.assay)&set(t.loc[t.series==s,'assay'])
 for feat,dst,dst2 in [('scaffold','novel','panel_new'),('generic','newgeneric','generic_panel_new')]:
  deny=set(base[feat])|{'ACYCLIC','','NONE'}
  t.loc[t.series==s,dst]=~t.loc[t.series==s,feat].isin(deny)
  seen=regs[(regs.series==s)&regs[feat].isin(deny)].assay
  t.loc[t.series==s,dst2]=~t.loc[t.series==s,'assay'].isin(seen)
 t.loc[t.series==s,'target_new']=~t.loc[t.series==s,'accession'].isin(ref.accession)
 t.loc[t.series==s,'novel_vs_ChEMBL']=~t.loc[t.series==s,'scaffold'].isin(set(regs[regs.series.isin(train)].scaffold)|{'ACYCLIC',''})
t['strict']=t.novel&t.newgeneric&t.target_new
t['clean']=t.novel&t.same_key.astype(int).eq(1)&t.clear10.eq(1)
t['far']=t.novel&t.max_tanimoto.lt(.50)
t['novtarget']=t.novel&t.target_new
t['novgeneric']=t.novel&t.newgeneric
assert not set(t.loc[t.novel,'scaffold'])&set(regs[regs.series.isin(train)].scaffold)
assert not set(t.loc[t.strict,'generic'])&set(regs[regs.series.isin(train)].generic)
assert not set(t.loc[t.strict,'accession'])&set(p[p.series.isin(train)].accession)
# Reuse panel identifiers from the preceding manual annotation step.
review=pd.read_csv(B.parent/'policy/patent_screen.csv',usecols=['assay','review'])
omitted=review.loc[review.review.eq('categorical_present'),'assay'].str.split('_').str[0]
t['remaining']=~t.assay.str.split('_').str[0].isin(omitted)
t['novel_remaining']=t.novel&t.remaining
t['strict_remaining']=t.strict&t.remaining
t['fullkey']=t.novel & t.same_key.astype(int).eq(1)
t['all']=True
# The omission target is defined in the archived design notes.
import re
with ZipFile(D/'Additional_file_8.zip') as archive:
 notes=archive.read('transfer/README.md').decode('utf-8-sig')
 omitted_accession,=re.findall(r'no_main omits accession ([A-Z0-9]+) from novel',notes)
t['no_main']=t.novel&t.accession.ne(omitted_accession)
t=t.sort_values(keys).reset_index(drop=True)
t[keys+['eligible','accession','scaffold','generic','novel','newgeneric','panel_new','target_new','strict','clean','far','max_tanimoto']].to_csv(B/'cohorts.csv.gz',index=False,compression={'method':'gzip','mtime':0})
for k in ['same_key','arom_nn','n5','n6']:t[k]=t[k].astype(int)
chems=['arom_nn','n5','n6','ring_hetero_count','heavy_atoms']
ranks=['gap_min','near_max']
sets={'chemistry':chems,'boundary':ranks,'combined':chems+ranks}
def auc(y,z):
 y=np.asarray(y,dtype=int); a=y.sum()
 if a==0 or a==len(y): return np.nan
 return (rankdata(z)[y==1].sum()-a*(a+1)/2)/(a*(len(y)-a))
def ci(a):
 v=a[np.isfinite(a)]
 return np.quantile(v,[.025,.975]) if len(v)>0 else [np.nan,np.nan]
def boot(y,z,lab,w):
 # Panel-by-panel concordance counts, exact for ties even after resampling.
 p=lab[y==1];q=lab[y==0];u=z[y==1];v=z[y==0]
 a=np.zeros((w.shape[1],w.shape[1]))
 for i in np.unique(p):
  vs=np.sort(u[p==i])
  scores=len(vs)-(np.searchsorted(vs,v,'left')+np.searchsorted(vs,v,'right'))*.5
  a[i]=np.bincount(q,weights=scores,minlength=len(a))
 den=(w@np.bincount(p,minlength=len(a)))*(w@np.bincount(q,minlength=len(a)))
 num=np.sum((w@a)*w,axis=1)
 assert abs(a.sum()/(len(p)*len(q))-auc(y,z))<1e-8
 return np.divide(num,den,out=np.full(len(w),np.nan),where=den>0)
out=[];co=[];preds=[];dif=[];loo=[];macros=[]
def evaluate(q,g,scope,subset,label,fitmean):
 if not len(q): return
 lab,gr=pd.factorize(q.assay,sort=True);y=q[label].to_numpy().astype(int)
 nm=len(gr)
 w=np.random.default_rng(20261216).multinomial(nm,[1/nm]*nm,size=10000).astype(float)
 base=dict(selection=scope,outcome=label,series=g,split=subset,n=len(q),events=int(y.sum()),panels=nm,positive_panels=len(np.unique(lab[y==1])),scaffolds=q.scaffold.nunique(),targets=q.accession.nunique(),prevalence=y.mean(),train_prevalence=fitmean,brier_constant=np.mean((y-fitmean)**2))
 res={}
 for name in list(sets)+['turnover']:
  z=q[name].values.astype(float)
  v=auc(y,z);proba=name!='turnover'
  flag=(np.isfinite(v) and nm>1)
  boot_v=boot(y,z,lab,w) if flag else np.full(len(w),np.nan)
  lo,hi=ci(boot_v)
  by=[auc(y[lab==i],z[lab==i]) for i in range(nm)]
  within=[a for a in by if np.isfinite(a)]
  lv=[auc(y[lab!=i],z[lab!=i]) for i in range(nm)] if flag else [np.nan]*nm
  if subset in ('novel','strict','all'):
   for i,assay in enumerate(gr):loo.append({**base,'model':name,'assay':assay,'within':by[i],'leave_out':lv[i],'n_in':(lab==i).sum(),'events_in':y[lab==i].sum()})
  out.append({**base,'model':name,'auc':v,'auc_lo':lo,'auc_hi':hi,'valid_boot':np.isfinite(boot_v).sum(),'within_panels':len(within),'within_auc':np.mean(within) if within else np.nan,'loo_min':np.nanmin(lv) if flag else np.nan,'loo_max':np.nanmax(lv) if flag else np.nan,'ap':average_precision_score(y,z) if flag else np.nan,'mean_score':z.mean(),'brier':np.mean((y-z)**2) if proba else np.nan,'constant_score':np.ptp(z)<1e-12})
  res[name]=v,boot_v
 for a,b in [('combined','chemistry'),('combined','boundary'),('turnover','combined')]:
  dx=res[a][1]-res[b][1];lo,hi=ci(dx)
  dif.append({**base,'contrast':a+'-'+b,'diff':res[a][0]-res[b][0],'lower':lo,'upper':hi})
for scope,select,label in [('primary',t.eligible,'switch'),('all_different',t.fp_changed.eq(1),'switch'),('direction_C',t.eligible,'miss_C')]:
 tr=t[select&t.series.isin(train)]
 te=t[select&~t.series.isin(train)].copy()
 assert len(tr) and not set(tr.assay)&set(te.assay)
 for name,features in sets.items():
  m=make_pipeline(StandardScaler(),LogisticRegression(C=1,solver='lbfgs',tol=1e-10,max_iter=1000))
  m.fit(tr[features],tr[label])
  te[name]=m.predict_proba(te[features])[:,1]
  for j,f in enumerate(features):
   co.append([scope,label,name,len(tr),int(tr[label].sum()),f,m[0].mean_[j],m[0].scale_[j],m[1].coef_[0,j],m[1].intercept_[0]])
 preds.append(te.assign(selection=scope,outcome=label))
 for g,j in te.groupby('series'):
  for subset in (['all','novel','novgeneric','novtarget','strict','panel_new','generic_panel_new','far','clean','no_main','remaining','novel_remaining','strict_remaining','fullkey'] if g=='patent' else ['all','novel_vs_ChEMBL','novel','novgeneric','panel_new','clean','remaining','novel_remaining','fullkey']):
   evaluate(j[j[subset]],g,scope,subset,label,tr[label].mean())
for obj,file in [(pd.DataFrame(co,columns=['selection','outcome','model','n','events','feature','mean','scale','slope','intercept']),'coefficients'),(pd.DataFrame(out),'evaluation'),(pd.DataFrame(dif),'paired_differences'),(pd.DataFrame(loo),'influence'),(pd.concat(preds),'scores')]:
 obj.to_csv(B/(file+'.csv'),index=False,float_format='%.10g')
r=pd.DataFrame(out)
print(r.query('selection=="primary" and series=="patent" and split in ["novel","strict","far","panel_new"]')[['split','model','n','events','panels','positive_panels','auc','auc_lo','auc_hi','within_auc','ap','brier','brier_constant']].round(3).to_string(index=False))
