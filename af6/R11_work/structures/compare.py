"""Experimental PDB fragment superpositions by coordinates, independent of retrieval outcomes."""
import os
for n in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
 os.environ[n]='1'
import argparse,json,sys,gzip,warnings,hashlib,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np,pandas as pd
import biotite
import biotite.structure as S
base=Path(__file__).resolve().parent
def init(root):
 global raw,meta
 raw=json.loads(gzip.decompress((root/'traces.json.gz').read_bytes()))
 m=pd.read_csv(root/'representatives.csv',dtype={'chain':str,'pdb':str})
 meta={r.accession+'_'+str(r.priority):r for r in m.itertuples()}
@lru_cache(None)
def get(key):
 residues=raw[key]
 aa=[];p=[];atm=[];xyz=[]
 for pos,auth,unip,name,code,dat in residues:
  for k in ['N','CA','C','O','CB']:
   if k in dat:
    aa.append(name);p.append(pos);atm.append(k);xyz.append(dat[k])
 s=S.AtomArray(len(aa))
 s.atom_name=np.array(atm);s.res_name=np.array(aa);s.res_id=np.array(p)
 s.element=np.array([x[0] for x in atm]);s.chain_id=np.repeat('A',len(aa));s.coord=np.asarray(xyz,dtype=np.float32)
 assert S.get_residue_count(s)==len(raw[key])
 return s
def score(task):
 k,l=task;d,e=meta[k],meta[l];a,b=get(k),get(l)
 result=dict(accession1=d.accession,accession2=e.accession,pdb1=d.pdb,chain1=d.chain,pdb2=e.pdb,chain2=e.chain,
 length1=d.observed,length2=e.observed,same_pdb=int(d.pdb==e.pdb),R10_count=d.R10+e.R10,R9_patent_count=d.R9_patent+e.R9_patent,
 ChEMBL_count=d.ChEMBL+e.ChEMBL)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',category=RuntimeWarning)
  try:
   fit,t,idx,jdx=S.superimpose_structural_homologs(a,b,structural_alphabet='3di',reference_length='longer',max_iterations=30)
  except (ValueError,IndexError,np.linalg.LinAlgError) as ex:return dict(**result,error=str(ex)),[]
 x=a[idx];y=fit[jdx];dist=np.linalg.norm(x.coord-y.coord,axis=-1)
 assert all(x.atom_name=='CA') and all(y.atom_name=='CA')
 assert np.all(np.diff(x.res_id)>0) and np.all(np.diff(y.res_id)>0)
 n=len(idx);lo=max(d.observed,e.observed);sh=min(d.observed,e.observed)
 if not len(dist) or not np.isfinite(dist).all():return dict(**result,error='invalid_alignment'),[]
 def tm(L):return np.sum(1/(1+(dist/(1.24*np.cbrt(L-15)-1.8))**2))/L
 val=tm(lo);cov=n/lo
 assert np.isclose(val,S.tm_score(a,fit,idx,jdx,reference_length=lo),atol=1e-5)
 records=[]
 similar=int(val>=.50 and cov>=.70)
 if similar or d.accession==e.accession:
  for ii,jj,separation,r1,r2 in zip(x.res_id,y.res_id,dist,x.res_name,y.res_name):
   records.append((k,l,ii,jj,ii-d.start+d.unp_begin,jj-e.start+e.unp_begin,r1,r2,float(separation)))
 return dict(**result,aligned=n,coverage1=n/d.observed,coverage2=n/e.observed,coverage_long=cov,
 tm_long=val,tm_short=tm(sh),mismatch_fraction=np.mean(x.res_name!=y.res_name),rmsd_A=np.sqrt(np.mean(dist**2)),median_A=np.median(dist),pairs_5A=int((dist<=5).sum()),similar=similar,strict=int(val>=.6 and cov>=.75),error=''),records
def execute(ex,jobs,out,prefix):
 rows=[];details=[]
 for i,(row,r) in enumerate(ex.map(score,jobs,chunksize=9)):
  rows.append(row);details.extend(r)
  if i and i%500==0:print(prefix,i,flush=True)
 tab=pd.DataFrame(rows)
 print(prefix,len(tab),'success',tab.error.eq('').sum(),'similar',tab.similar.sum(),'strict',tab.strict.sum(),flush=True)
 tab.to_csv(out/f'{prefix}.csv',index=False,float_format='%.8g',lineterminator='\n')
 if details:
  pd.DataFrame(details,columns=['trace1','trace2','label1','label2','uniprot1','uniprot2','residue1','residue2','ca_distance_A']).to_csv(out/f'{prefix}_correspondences.csv.gz',index=False,float_format='%.6g',lineterminator='\n',compression={'method':'gzip','mtime':0})
 return tab
def main(args):
 root=args.src;out=args.out;out.mkdir(exist_ok=True,parents=True)
 init(root);keys=sorted(meta);first=[k for k in keys if k.endswith('_1')];repeat=[k for k in keys if k.endswith('_2')]
 with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(root,)) as e:
  positive=execute(e,[(x[:-1]+'1',x) for x in repeat],out,'within_accession')
  test=execute(e,list(itertools.combinations(first,2)),out,'pairs')
  reverse=[(r.accession2+'_1',r.accession1+'_1') for r in test.itertuples() if r.similar==1]
  execute(e,reverse,out,'reversed_similar')
  second=execute(e,list(itertools.combinations(repeat,2)),out,'alternate_pairs')
  print('version',biotite.__version__,np.__version__,pd.__version__)
if __name__=='__main__':
 cli=argparse.ArgumentParser()
 cli.add_argument('--src',type=Path,default=base)
 cli.add_argument('--out',type=Path,default=base)
 cli.add_argument('--workers',type=int,default=6)
 main(cli.parse_args())
