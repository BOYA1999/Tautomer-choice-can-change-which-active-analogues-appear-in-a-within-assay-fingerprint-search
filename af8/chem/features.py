"""Reconstruct structural features for each active query and all screening-library scaffolds."""
import os,sys,zipfile
from pathlib import Path
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from rdkit import Chem,RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize as std
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
HERE=Path(__file__).resolve().parent
SRC=Path(os.environ['SUBMISSION'])
KEY=['series','assay','query']
BASE=['initial','additional','patent']
COHORTS=BASE+['heldout','extension']
LATER={'heldout':'R10_work/metrics/run/','extension':'R11_work/extension/run/'}
READ=[(2,'results/structures.csv'),(2,'results/repeat/structures.csv'),(2,'external/evidence/patent_structures.csv.gz'),(6,'R10_work/output/patent_structures.csv.gz'),(6,'R11_work/extension/output/patent_structures.csv.gz')]
RDLogger.DisableLog('rdApp.warning')
te=std.TautomerEnumerator()
te.SetMaxTautomers(16)
te.SetMaxTransforms(1000)
uncharger=std.Uncharger()
fp=GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def read(i,path):
 with zipfile.ZipFile(SRC/f'Additional_file_{i}.zip') as z:
  return pd.read_csv(z.open(path),compression='gzip' if path.endswith('.gz') else None,low_memory=False)
def save(df,path):
 df.to_csv(HERE/path,index=False,lineterminator='\n',float_format='%.10g',compression={'method':'gzip','mtime':0} if path.endswith('.gz') else None)
def structures():
 frames=[]
 for series,(index,path) in zip(COHORTS,READ):
  x=read(index,path)
  if 'reason' in x:x=x[x.reason=='kept']
  if series in LATER:x=x[x.cohort==series]
  frames.append(x.rename(columns={'compound':'query'}).assign(series=series)[KEY+['source_smiles','parent','canonical','achiral','p_key','c_key','same_key','same_fp']])
 v=pd.concat(frames,ignore_index=True).sort_values(KEY).reset_index(drop=True)
 assert not v.duplicated(KEY).any()
 assert (v.p_key.eq(v.c_key)==v.same_key).all()
 assert not v.isna().any().any()
 return v
def queries():
 frames=[]
 for series in COHORTS:
  if series in LATER:
   x=read(6,LATER[series]+'queries.csv.gz')
   x=x[x.cohort==series].rename(columns={'compound':'query','primary':'unique_first','ECFP4_diff':'fp_changed','ECFP4_switch':'switch','ECFP4_changed':'active_change','ECFP4_clear':'clear10','ECFP4_hitP':'better_P','ECFP4_hitC':'better_C'})
  else:x=read(2,'external/evidence/'+series+'_rankings.csv.gz')
  x=x.assign(series=series)
  frames.append(x[KEY+['unique_first','fp_changed','available','switch','active_change','clear10','better_P','better_C']])
 w=pd.concat(frames,ignore_index=True).sort_values(KEY).reset_index(drop=True)
 assert not w.empty and not w.duplicated(KEY).any()
 assert w.better_P.ne(w.better_C).eq(w.switch).all()
 return w
def scaffold_features(s):
 c=Chem.MolFromSmiles(s)
 assert c is not None,s
 Chem.RemoveStereochemistry(c)
 sc=MurckoScaffold.GetScaffoldForMol(c)
 scaffold=Chem.MolToSmiles(sc) if sc.GetNumAtoms() else 'ACYCLIC'
 generic=Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc)) if sc.GetNumAtoms() else 'ACYCLIC'
 rings=c.GetRingInfo().AtomRings()
 hetero={a.GetIdx() for a in c.GetAtoms() if a.GetAtomicNum() not in (1,6) and a.IsInRing()}
 n={a.GetIdx() for a in c.GetAtoms() if a.GetAtomicNum()==7 and a.IsInRing()}
 def has(group,size):
  return int(any(len(r)==size and any(i in group for i in r) for r in rings))
 hetar=int(any(c.GetAtomWithIdx(i).GetIsAromatic() for i in hetero))
 return scaffold,generic,has(hetero,5),has(hetero,6),has(n,5),has(n,6),hetar,len(hetero),len(rings),c.GetNumHeavyAtoms()
def htype(row):
 src,parent,canonical,achiral,same_fp=row
 if parent==canonical:
  assert same_fp
  return 'unchanged',0,0,0,'none'
 p=Chem.MolFromSmiles(parent)
 Chem.RemoveStereochemistry(p)
 if Chem.MolToSmiles(p)==achiral:
  assert same_fp
  return 'unchanged',0,0,0,'none'
 p=uncharger.uncharge(std.FragmentParent(std.DisconnectOrganometallics(std.Cleanup(Chem.MolFromSmiles(src)))))
 c=te.Canonicalize(p)
 Chem.SanitizeMol(p);Chem.SanitizeMol(c)
 assert (Chem.MolToSmiles(p),Chem.MolToSmiles(c))==(parent,canonical),(src,parent,canonical)
 for m in (p,c):Chem.RemoveStereochemistry(m)
 assert Chem.MolToSmiles(c)==achiral
 assert (fp.GetFingerprint(p)==fp.GetFingerprint(c))==same_fp
 def atoms(m):return [(a.GetAtomicNum(),a.GetIsotope()) for a in m.GetAtoms()]
 def edges(m):return sorted(tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in m.GetBonds())
 assert atoms(p)==atoms(c) and edges(p)==edges(c)
 dif=[]
 for i,(a,b) in enumerate(zip(p.GetAtoms(),c.GetAtoms())):
  dh=b.GetTotalNumHs()-a.GetTotalNumHs()
  if dh:dif.append((dh,a.GetSymbol(),i,a.GetIsAromatic() and b.GetIsAromatic()))
 if sorted(x[0] for x in dif)!=[-1,1]:return ('multiple' if dif else 'no_net_H'),0,0,0,'complex'
 htype='-'.join(sorted(x[1] for x in dif))
 arom_nn=int(htype=='N-N' and all(x[3] for x in dif))
 shared=int(any(all(x[2] in ring for x in dif) for ring in p.GetRingInfo().AtomRings()))
 return 'aromatic_N-N' if arom_nn else htype,arom_nn,1,shared,'-'.join(x[1] for x in sorted(dif))
def check(x):
 co=read(4,'decision/run/chemistry.csv.gz')
 j=co[KEY+['chemistry']].merge(x,on=KEY,validate='1:1')
 assert len(j)==len(co) and j.hshift.eq(j.chemistry).all()
 for series,root in LATER.items():
  y=read(6,root+'chemistry.csv.gz').rename(columns={'compound':'query'}).assign(series=series)
  j=y[KEY+['aromatic_both','single_H','donor_acceptor']].merge(x,on=KEY,validate='1:1')
  assert len(j)==len(y)
  assert j.single_H.eq(j.single_h).all()
  assert (j.single_H.eq(1)&j.donor_acceptor.eq('N-N')&j.aromatic_both.eq(1)).eq(j.arom_nn).all()
  assert j.loc[j.single_H==1,'donor_acceptor'].eq(j.loc[j.single_H==1,'direction']).all()
def main():
 v=structures()
 print('registrations',v.groupby('series').size().to_dict(),len(v))
 w=queries()
 q=w[KEY].merge(v,on=KEY,how='inner',validate='1:1')
 assert len(q)==len(w) and w.fp_changed.eq(~q.same_fp).all()
 unique=v.achiral.drop_duplicates()
 print('unique',len(unique))
 with ProcessPoolExecutor(max_workers=int(os.environ.get('NWORKERS',6))) as pool:
  feat=list(pool.map(scaffold_features,unique,chunksize=140))
  out=pd.DataFrame(feat,columns=['scaffold','generic','hetero5','hetero6','n5','n6','heteroaromatic','ring_hetero_count','ring_count','heavy_atoms'])
  out['achiral']=unique.values
  reg=v.merge(out,on='achiral',validate='m:1')
  save(reg[KEY+['scaffold','generic']],'registry.csv.gz')
  print('registry written',reg.scaffold.nunique(),reg.generic.nunique())
  q=q.merge(out,on='achiral',validate='m:1')
  args=q[['source_smiles','parent','canonical','achiral','same_fp']].itertuples(index=False,name=None)
  res=list(pool.map(htype,args,chunksize=80))
 q=pd.concat([q,pd.DataFrame(res,columns=['hshift','arom_nn','single_h','shared_ring','direction'])],axis=1)
 q['same_key']=q.same_key.astype(int)
 q=q[KEY+['scaffold','generic','hshift','arom_nn','hetero5','hetero6','n5','n6','heteroaromatic','ring_hetero_count','ring_count','heavy_atoms','same_key','single_h','shared_ring','direction']]
 check(q)
 print(q.groupby(['series','hshift']).size().unstack().fillna(0).to_string())
 save(q,'features.csv.gz')
if __name__=='__main__': main()
