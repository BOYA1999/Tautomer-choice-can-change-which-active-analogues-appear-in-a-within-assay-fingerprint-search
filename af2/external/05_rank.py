"""Paired ranking from the actual assay-specific compound sets and review workloads."""
from pathlib import Path
import sys, numpy as np, pandas as pd
from rdkit import Chem, DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
F=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
B=Path(__file__).resolve().parent
O=B/'evidence'
def order(fp,lib,i,ids):
 t=np.array(DataStructs.BulkTanimotoSimilarity(fp,lib))
 idx=ids[np.argsort(-t[ids],kind='stable')][:21]
 return np.sum(t>=t[i])==1,t[i],idx,t[idx]
def do(assay,d,cohort):
 d=d.sort_values('cid').reset_index(drop=True)
 ids=d.compound.to_numpy();key=d.source_block.to_numpy();ach=d.achiral.to_numpy();v=d.nM.to_numpy()
 assert len(set(ids))==len(d)
 fp=[[F.GetFingerprint(Chem.MolFromSmiles(x)) for x in d[k]] for k in ('parent','canonical')]
 rows=[]
 for i,w in enumerate(d.itertuples()):
  if v[i]>1000:continue
  cand=np.flatnonzero((key!=key[i])&(ach!=ach[i]))
  assert len(cand)>=11
  # Self checks and both candidate rankings have no activity inputs.
  pp=order(fp[0][i],fp[0],i,cand)
  cp=order(fp[1][i],fp[0],i,cand) if not w.same_fp else pp
  cc=order(fp[1][i],fp[1],i,cand)
  pc=order(fp[0][i],fp[1],i,cand) if not w.same_fp else cc
  four=pp[0] and cp[0] and cc[0] and pc[0] and min(pp[1],cp[1],cc[1],pc[1])>=.5
  p,c=pc[2],cc[2]
  P=p[:10];C=c[:10];union=np.union1d(P,C);k=len(union)
  a=P[v[P]<=1000];b=C[v[C]<=1000];better=10*v<=v[i]+1e-10
  y=lambda seq:int(np.any(better[seq]))
  fmt=lambda xx:'|'.join(ids[xx])
  def clear(e,n):return n==0 or len(e)<=n or e[n-1]>e[n]
  row=dict(cohort=cohort,assay=assay,query=ids[i],set=w.set,endpoint=w.endpoint,query_nM=v[i],
    new_target=int(getattr(w,'new_target',0)),conservative=int(getattr(w,'conservative',0)),
    fp_changed=int(not w.same_fp),same_key=int(w.same_key),unique_first=int(pc[0] and cc[0]),
    clear10=int(clear(pc[3],10) and clear(cc[3],10)),common=int(four),available=int(y(cand)),
    any_change=int(k>10),active_change=int(set(a)!=set(b)),active_number=int(len(a)!=len(b)),
    active_P=len(a),active_C=len(b),better_P=y(P),better_C=y(C),switch=int(y(P)!=y(C)),
    best_P=v[P].min(),best_C=v[C].min(),extra=k-10,U=y(union),extend_C=y(c[:k]),extend_P=y(p[:k]),
    tie_free_extension=int(clear(pc[3],k) and clear(cc[3],k)),P_ids=fmt(p[:k]),C_ids=fmt(c[:k]),
    pc_self=pc[1],cp_self=cp[1],unique_pp=int(pp[0]),unique_cp=int(cp[0]),unique_pc=int(pc[0]),unique_cc=int(cc[0]))
  for tag,f,g in [('C',cc,pc),('P',pp,cp)]:
   u,gx=f[2][:10],g[2][:10]
   n1=int(sum(f[3][:10]>=.5));n2=int(sum(g[3][:10]>=.5));e=min(n1,n2)
   for what,x in [('matched',u),('other',gx)]:row[tag+'_fixed_'+what]=y(x)
   row[tag+'_n_m']=n1;row[tag+'_n_u']=n2
   row[tag+'_filter_matched']=y(u[:n1]);row[tag+'_filter_other']=y(gx[:n2])
   row[tag+'_equal_matched']=y(u[:e]);row[tag+'_equal_other']=y(gx[:e])
   row[tag+'_equal_clear']=int(clear(f[3],e) and clear(g[3],e))
  if w.same_fp:assert not row['active_change'] and not row['switch'] and k==10
  rows.append(row)
 return rows
def main(orig):
 for co in ['initial','additional','patent']:
  panel=co=='patent'
  old=orig/'results'/('repeat' if co=='additional' else '')
  d=pd.read_csv(O/'patent_structures.csv.gz') if panel else pd.read_csv(old/'structures.csv').query('reason=="kept"').copy()
  d['cid']=d.compound.str[6:].astype(int)
  out=[]
  for a,g in d.groupby('assay'):
   out+=do(a,g,co)
  t=pd.DataFrame(out)
  if not panel:
   orig_r=pd.read_csv(old/'retrieval.csv.gz').query("index=='canonical'").set_index(['assay','query']).sort_index()
   df=t.set_index(['assay','query']).sort_index()
   assert df.index.equals(orig_r.index)
   for x,z in [('unique_first','both_unique'),('active_change','top10_active_changed'),('better_P','top10_better_P'),('better_C','top10_better_C'),('clear10','clear10')]:
    assert (df[x]==orig_r[z]).all(),(co,x)
   for nm in ['C_ids','P_ids']:
    assert (df[nm].str.split('|').map(lambda q:'|'.join(q[:10]))==orig_r[nm]).all()
   assert (df.common <= df.unique_first).all()
  t.to_csv(O/(co+'_rankings.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
  a=t.query('unique_first==1')
  b=t.query('common==1')
  print(co,'all',len(t),'unique first',len(a),'panels',a.assay.nunique(),'changed, switch, extra, union, extending C and P',a[['active_change','switch','extra','U','extend_C','extend_P']].sum().to_dict(),flush=True)
  print('common',len(b),'contrasts',[(b['C_'+s+'_matched']-b['C_'+s+'_other']).sum() for s in ('fixed','filter','equal')],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))