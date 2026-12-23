"""Recalculate ECFP4 competition at rank ten and the two-place exchange from archived registrations."""
from pathlib import Path
import os,zipfile,json,hashlib
from functools import lru_cache
import pandas as pd,numpy as np
import rdkit
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.warning')
B=Path(__file__).resolve().parent
D=Path(os.environ['SUBMISSION'])
SOURCES=['initial','additional','patent','heldout','extension']
AF2='external/evidence/'
AF6={'heldout':'R10_work/metrics/run/','extension':'R11_work/extension/run/'}
generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def table(n,f):
 with zipfile.ZipFile(D/f'Additional_file_{n}.zip') as z:
  with z.open(f) as fp:
   return pd.read_csv(fp,compression='gzip' if f.endswith('gz') else None,low_memory=False)
def write(df,f):
 df.to_csv(B/f,index=False,float_format='%.13g',lineterminator='\n',
           compression={'method':'gzip','mtime':0,'compresslevel':5} if f.endswith('.gz') else None)
@lru_cache(maxsize=20000)
def fp(s):return generator.GetFingerprint(Chem.MolFromSmiles(s))
def vec(q,L,mask):
 scores=np.array(DataStructs.BulkTanimotoSimilarity(q,L))
 idx=mask[np.argsort(-scores[mask],kind='stable')]
 return scores,idx
def make_input(s):
 if s in AF6:
  base=AF6[s]
  d=table(6,base+'records.csv').query("cohort==@s").copy()
  y=table(6,base+'rankings.csv.gz').query("method=='ECFP4' and cohort==@s").copy()
  t=table(6,base+'queries.csv.gz').query("cohort==@s").copy()
  y=y.merge(t[['assay','compound','ECFP4_changed','ECFP4_switch','ECFP4_repl','ECFP4_hitP','ECFP4_hitC','available']].rename(columns={'compound':'query'}),on=['assay','query'],validate='1:1')
  y=y.rename(columns={'vector_changed':'fp_changed','ECFP4_changed':'active_change','ECFP4_switch':'switch','ECFP4_repl':'extra','ECFP4_hitP':'better_P','ECFP4_hitC':'better_C'})
  origin=table(6,base+'lists.csv.gz').query("cohort==@s and k==10 and method=='OtherForm'")
 else:
  base={'initial':'results/structures.csv','additional':'results/repeat/structures.csv','patent':AF2+'patent_structures.csv.gz'}[s]
  d=table(2,base)
  if s!='patent':d=d[d.reason.eq('kept')].copy()
  d['P']=d.parent;d['C']=d.canonical
  y=table(2,AF2+s+'_rankings.csv.gz')
  origin=table(4,'decision/run/lists.csv.gz').query("series==@s and k==10 and method=='OtherForm'")
 d['cid']=d.compound.str.extract(r'(\d+)$')[0].astype('int64')
 return d.sort_values(['assay','cid']),y,origin
def panel(s,aid,g,F,L):
 ids=g.compound.to_numpy();v=g.nM.to_numpy();key=g.source_block.to_numpy();ach=g.achiral.to_numpy()
 assert np.all(np.diff(g.cid.to_numpy())>0) and not pd.isna(key).any() and not pd.isna(ach).any()
 lib=[fp(a) for a in g.C]
 def fmt(x):return '|'.join(ids[x])
 for i in np.flatnonzero(v<=1000):
  mask=np.flatnonzero((key!=key[i]) & (ach!=ach[i]))
  assert len(mask)>=11
  q=fp(g.P.iat[i]);changed=int(q!=lib[i])
  pc,p=vec(q,lib,mask)
  cc,c=vec(lib[i],lib,mask) if changed else (pc,p)
  a,b=pc[p],cc[c]
  u=int((pc>=pc[i]).sum()==1 and (cc>=cc[i]).sum()==1)
  pp=p[:10];ccs=c[:10]
  turnover=10-len(set(pp)&set(ccs))
  clear=int(a[9]>a[10] and b[9]>b[10])
  near=lambda t:int(np.sum(np.abs(t-t[9])<=.01+1e-12)-1)
  n1,n2=near(a),near(b)
  inf_p,inf_c=a[9]-a[10],b[9]-b[10]
  score_diff=pc[mask]-cc[mask]
  f=dict(series=s,assay=aid,query=ids[i],p10=a[9],p11=a[10],c10=b[9],c11=b[10],gap_p=inf_p,gap_c=inf_c,gap_min=min(inf_p,inf_c),
         near_p=n1,near_c=n2,near_max=max(n1,n2),turnover=turnover,unique_first=u,fp_changed=changed,clear10=clear,
         clear8=int(a[7]>a[8] and b[7]>b[8]),index_size=len(mask),query_fp_similarity=DataStructs.TanimotoSimilarity(q,lib[i]),
         gap8_p=a[7]-a[8],gap8_c=b[7]-b[8],span8_11_p=a[7]-a[10],span8_11_c=b[7]-b[10],
         max_shift=float(np.abs(score_diff).max()),shift_range=float(np.ptp(score_diff)),P_ids=fmt(pp),C_ids=fmt(ccs))
  # Assign the measured labels only after forming both rankings.
  positive=v*10<=v[i]+1e-10
  count=int(positive[mask].sum())
  act=v<=1000
  hp=int(positive[pp].any());hc=int(positive[ccs].any())
  f.update(available=int(count>0),opportunities=count,active_change=int(set(pp[act[pp]])!=set(ccs[act[ccs]])),
           switch=int(hp!=hc),hit_p=hp,hit_c=hc)
  for side,o,other,sc,sc2 in [('P',p,c,pc,cc),('C',c,p,cc,pc)]:
   lead=o[:8];base=o[:10]; leadset=set(lead)
   rem=[j for j in other[:11] if j not in leadset]
   tail=rem[:2];hyb=np.r_[lead,tail]
   assert len(set(hyb))==10
   ok=int(positive[base].any());hy=int(positive[hyb].any())
   tag=side.lower()
   f['hybrid_'+tag]=hy;f['first9_'+tag]=int(positive[o[:9]].any())
   f['n_sub_'+tag]=len(set(tail)-set(base))
   f['clear_fill_'+tag]=int(sc2[rem[1]]>sc2[rem[2]])
   if not changed:assert ok==hy and turnover==0
   if not (changed and count):continue
   removed=[j for j in base if j not in set(hyb)]
   added=[j for j in tail if j not in set(base)]
   a8=int(sc[o[7]]>sc[o[8]]);a10=int(sc[o[9]]>sc[o[10]])
   strict=int(a8 and a10 and f['clear_fill_'+tag])
   first=int(np.flatnonzero(positive[base])[0]+1) if ok else 0
   if ok>hy:assert first in (9,10) and positive[removed].any()
   if ok<hy:assert positive[added].any()
   fmtnm=lambda xx:'|'.join('%.12g'%v[j] for j in xx)
   L.append(dict(series=s,assay=aid,query=ids[i],side=side,nM=v[i],unique_first=u,base=ok,hit=hy,gain=int(hy>ok),loss=int(hy<ok),delta=hy-ok,
                 first_hit_rank=first,n_base_hits=int(positive[base].sum()),prefix_hit=int(positive[lead].any()),
                 n_sub=len(added),selected=fmt(tail),added=fmt(added),removed=fmt(removed),added_nM=fmtnm(added),removed_nM=fmtnm(removed),
                 before_ids=fmt(base),before_nM=fmtnm(base),after_ids=fmt(hyb),after_nM=fmtnm(hyb),old_best=v[base].min(),new_best=v[hyb].min(),
                 before_rank_9=v[o[8]],before_rank_10=v[o[9]],turnover=turnover,gap=sc[o[9]]-sc[o[10]],near=f['near_'+tag],gap_min=f['gap_min'],
                 clear10=clear,clear10_start=a10,clear8_start=a8,clear_fill=f['clear_fill_'+tag],clear_decision=strict,
                 same_key=int(g.same_key.iat[i]),opportunities=count))
  F.append(f)
def check(s,q,h,stored,origin):
 k=['assay','query']
 q=q.set_index(k).sort_index();y=stored.set_index(k).sort_index()
 assert q.index.is_unique and q.index.equals(y.index)
 for col,x in [('unique_first','unique_first'),('clear10','clear10'),('available','available'),('switch','switch'),('turnover','extra'),('hit_p','better_P'),('hit_c','better_C'),('active_change','active_change'),('fp_changed','fp_changed')]:
  bad=q[col]!=y[x];assert not bad.any(),(s,col,q[bad].index[:3])
 for side in ['P_ids','C_ids']:
  assert (q[side]==y[side].map(lambda z:'|'.join(z.split('|')[:10]))).all()
 k.append('side')
 all_h=h.set_index(k).sort_index();orig=origin.set_index(k).sort_index()
 # The original encoder comparison required a common input subset. Verify all shared lists.
 shared=orig.index.intersection(all_h.index)
 assert orig.index.is_unique and all_h.index.is_unique
 assert len(shared)==len(all_h)==len(orig),(s,len(shared),len(all_h),len(orig))
 for x in ['selected','base','hit','gain','loss']:
  a=all_h.loc[shared,x];b=orig.loc[shared,x]
  assert (a==b).all(),(s,x,a[a!=b].iloc[:5],b[a!=b].iloc[:5])
 return dict(series=s,queries=len(q),two_rankings=2*len(q),lists=len(shared),primary_pairs=int(h.unique_first.sum()//2))
def main():
 features=[];lists=[];audit=[]
 for s in SOURCES:
  f=[];l=[];d,stored,origin=make_input(s)
  for aid,g in d.groupby('assay',sort=True):panel(s,aid,g,f,l)
  q=pd.DataFrame(f);h=pd.DataFrame(l)
  audit.append(check(s,q,h,stored,origin))
  print(audit[-1],flush=True)
  features.append(q);lists.append(h)
  fp.cache_clear()
 f=pd.concat(features,ignore_index=True)
 h=pd.concat(lists,ignore_index=True)
 assert not f.empty and f.duplicated(['series','assay','query']).sum()==0
 write(f.drop(columns=['P_ids','C_ids']),'features.csv.gz')
 write(h,'lists.csv.gz')
 write(pd.DataFrame(audit),'verification.csv')
 print('Versions',rdkit.__version__,np.__version__,pd.__version__)
if __name__=='__main__':main()
