"""No training. Compare test-assay event rates to rates from other target annotations."""
from pathlib import Path
from collections import Counter
import pandas as pd, numpy as np
from scipy.stats import rankdata
import re,math,sys,unicodedata
B=Path(__file__).resolve().parent
F=B.parent/'features';S=B.parent/'structures'
def clean(n):
 n=unicodedata.normalize('NFKD',str(n)).lower()
 n=' '.join(w for w in re.findall(r'[a-z0-9]+',n) if not w.isdigit())
 return Counter(n[i:i+3] for i in range(len(n)-2))
def cosine(a,b):
 if not a or not b:return 0.
 return sum(v*b.get(k,0) for k,v in a.items())/math.sqrt(sum(x*x for x in a.values())*sum(x*x for x in b.values()))
def tokens(value):return {x.strip() for x in value.split('|') if x.strip()}
def jacc(a,b):return len(a&b)/len(a|b) if a and b else 0.
def auc(v,x):
 y=np.array(v)>0;n=y.sum();z=len(y)-n
 if n*z==0:return np.nan
 return (rankdata(np.asarray(x))[y].sum()-n*(n+1)/2)/(n*z)
def ci(v):
 v=np.asarray(v,dtype=float);n=len(v)
 if n<2:return np.nan,np.nan
 r=np.random.default_rng(20261216).integers(0,n,size=(10000,n))
 return tuple(np.quantile(v[r].mean(axis=1),[.025,.975]))
p=pd.read_csv(B/'panels.csv')
a=pd.read_csv(F/'accessions.csv',keep_default_na=False).set_index('accession')
assert a.index.is_unique and not set(p.accession)-set(a.index)
p['fp_pct']=100*p.fp_changed_pool/p.registrations
p['active_pct']=100*p.changes/p.eligible
p['flip_pct']=100*p.switches/p.eligible
p['opp_pct']=100*p.switches/p.diff_opportunity
p['method_n']=2*p.paired_models
for meth in ['ECFP4','ChemBERTa','MoLFormer']:p[meth+'_pct']=100*p[meth+'_hits']/p.method_n
src=p[p.series.isin(['initial','additional'])&p.eligible.gt(0)].set_index('accession',drop=False)
old=p[p.series.eq('patent')].set_index('accession',drop=False)
h=p[p.series.eq('heldout')].set_index('accession',drop=False)
assert all(len(t)>0 and t.index.is_unique for t in (src,old,h))
same=old.loc[h.index].add_prefix('reference_').join(h.add_prefix('test_'))
same.to_csv(B/'same_target.csv',index=False)
nov=old[old.unseen]
assert len(nov)>0 and not(set(nov.index)&set(src.index))
classes={acc:tokens(l) for acc,l in a.protein_class.items()}
dom={acc:tokens(l) for acc,l in a.pfam.items()}
fun={acc:{k for k in tokens(l) if k.replace('GO:','').lstrip('0') not in ['3674','5488','5515']} for acc,l in a.go_mf.items()}
names={r.assay:clean(r.name) for r in p.itertuples()}
xyz={}
if (S/'pairs.csv').exists():
 for r in pd.read_csv(S/'pairs.csv').itertuples():
  val=float(r.tm_long) if str(r.similar).lower() in ['1','true','1.0'] else 0.
  xyz[r.accession1,r.accession2]=xyz[r.accession2,r.accession1]=val
seq={}
if (B.parent/'homology/sequence_pairs.csv').exists():
 for r in pd.read_csv(B.parent/'homology/sequence_pairs.csv').itertuples():
  if str(r.similar).lower() in ['1','true','1.0']:seq[r.accession1,r.accession2]=float(r.identity)
refs=[];hits=[];out=[]
modes=['Pfam','GO','name','class']+(['3D'] if xyz else [])
def choose(acc,query,mode,rr):
 sims={}
 for obj in rr.itertuples():
  b=obj.accession
  if b==acc:continue
  if mode=='seq':val=seq.get((acc,b),0)
  elif mode=='3D':val=xyz.get((acc,b),0)
  elif mode=='name':val=cosine(names[query.assay],names[obj.assay])
  else:
   D={'GO':fun,'Pfam':dom,'class':classes}[mode]
   val=jacc(D[acc],D[b])
  if val>0 and (mode!='name' or val>=.40):sims[b]=val
 if not sims:return [],0.
 top=max(sims.values())
 return sorted(k for k,v in sims.items() if abs(v-top)<1e-10),top
def describe(j,tag,mode,event,scope):
 v=j['actual_'+event].values;est=j['pred_'+event].values;base=j['base_'+event].values
 err=np.abs(est-v);flat=np.abs(base-v);delta=err-flat
 lo,hi=ci(delta)
 return dict(test=tag,match=mode,scope=scope,outcome=event,n=len(j),eligible_queries=j.eligible.sum(),affected=int((v>0).sum()),source_affected=int((est>0).sum()),both_affected=int(((est>0)&(v>0)).sum()),observed_mean=v.mean(),predicted_mean=est.mean(),mae=err.mean(),flat_mae=flat.mean(),zero_mae=np.abs(v).mean(),delta=delta.mean(),lo=lo,hi=hi,auc=auc(v,est),pool_fp_auc=auc(v,j.fp_pct),changes=j.changes.sum(),switches=j.switches.sum(),distinct_opportunities=j.diff_opportunity.sum(),different_input_queries=j.paired_models.sum(),ECFP4=j.ECFP4_hits.sum(),ChemBERTa=j.ChemBERTa_hits.sum(),MoLFormer=j.MoLFormer_hits.sum())
def align(tag,test,ref,modes):
 local=[]
 for acc,query in test.iterrows():
  rr=ref if acc not in ref.index or tag=='same' else ref.drop(index=acc)
  for mode in modes:
   if tag=='same':near,top=[acc],1.
   else:near,top=choose(acc,query,mode,rr)
   t=rr.loc[near]
   dat=dict(test=tag,match=mode,accession=acc,name=query['name'],assay=query.assay,flag=query.flag,eligible=query.eligible,changes=query.changes,switches=query.switches,diff_opportunity=query.diff_opportunity,fp_pct=query.fp_pct,paired_models=query.paired_models,ECFP4_hits=query.ECFP4_hits,ChemBERTa_hits=query.ChemBERTa_hits,MoLFormer_hits=query.MoLFormer_hits,score=top,source_n=len(t),reference='|'.join(near),source_names='|'.join(t['name']),source_assays='|'.join(t.assay))
   if mode in ['Pfam','GO','class']:
    D={'GO':fun,'Pfam':dom,'class':classes}[mode]
    dat['shared_terms']='|'.join(sorted(set().union(*(D[b]&D[acc] for b in near))))
   for col in ['active_pct','flip_pct','opp_pct','ECFP4_pct','ChemBERTa_pct','MoLFormer_pct']:
    dat['actual_'+col]=query[col];dat['pred_'+col]=t[col].mean();dat['base_'+col]=rr[col].mean()
   local.append(dat)
 g=pd.DataFrame(local);hits.extend(local)
 if tag!='same':
  assert all(not row['accession'] in row['reference'].split('|') for row in local)
 main=['Pfam','GO','name']
 common=set.intersection(*(set(g[(g.match==k)&(g.source_n>0)].accession) for k in main)) if tag!='same' else set()
 for mode in modes:
  q=g[(g.match==mode)&(g.source_n>0)]
  for scope,z in [('available',q),('common',q[q.accession.isin(common)]),('metadata',q[~q.flag]),('high',q[q.score.ge(.65 if mode=='name' else .50)])]:
   if not len(z):continue
   for ev in ['active_pct','flip_pct','opp_pct','ECFP4_pct','ChemBERTa_pct','MoLFormer_pct']:
    j=z.dropna(subset=['actual_'+ev,'pred_'+ev])
    if len(j):out.append(describe(j,tag,mode,ev,scope))
withseq=modes+(['seq'] if seq else [])
align('novel',nov,src,withseq)
align('heldout',h,src,withseq)
align('same',h,old,['accession'])
align('increment',p[p.series.eq('temporal')].set_index('accession',drop=False),src,withseq)
# Same-source comparison to remaining original patents with the same protein explicitly removed.
align('other_patent',h,old,modes)
# Exploratory within-source structural cross-check, leaving out each accession.
align('within_chembl',src,src,['3D'])
align('within_patents',old,old,['3D'])
df=pd.DataFrame(out)
df.to_csv(B/'transfer_summary.csv',index=False,float_format='%.9g')
pd.DataFrame(hits).to_csv(B/'matches.csv',index=False,float_format='%.9g')
print(df.query("scope=='available' and test in ['novel','same','heldout'] and outcome=='active_pct'")[['test','match','n','affected','source_affected','both_affected','mae','flat_mae','delta','lo','hi','auc','pool_fp_auc']].round(3).to_string(index=False))
rows=[]
for tag,d in [('novel',nov),('heldout',h),('same_original',old.loc[h.index]),('ChEMBL',src),('patent',old)]:
 for col in ['active_pct','flip_pct']:
  v=d[col];rows.append(dict(test=tag,endpoint=col,n=len(d),eligible=d.eligible.sum(),affected=sum(v>0),changes=d.changes.sum(),events=d.switches.sum(),n_fp_changing=sum(d.fp_pct>0),pool_auc=auc(v,d.fp_pct),macro=v.mean(),zero_fp_positive=((d.fp_pct==0)&(v>0)).sum(),opportunities=d.diff_opportunity.sum()))
pd.DataFrame(rows).to_csv(B/'base_rates.csv',index=False)
print(pd.DataFrame(rows).head(4).to_string(index=False))

