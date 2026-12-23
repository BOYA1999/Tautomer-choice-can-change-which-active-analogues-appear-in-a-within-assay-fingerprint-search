"""Atom-index checks at the hydrogen-transfer sites and a post hoc local motif comparison."""
from features import *
import numpy as np
# These paired SMARTS are fixed analysis parameters. Only the two pattern columns are read.
with zipfile.ZipFile(SRC/'Additional_file_8.zip') as archive, archive.open('chem/local_pair.csv') as src:
 patterns=pd.read_csv(src,usecols=['P_smarts','C_smarts']).drop_duplicates()
 assert len(patterns)==1
 P,C=patterns.iloc[0][['P_smarts','C_smarts']]
patt=Chem.MolFromSmarts(P)
catt=Chem.MolFromSmarts(C)
assert patt is not None and catt is not None

def local(row):
 src,parent,canonical,same_fp=row
 if same_fp and not ('[nH]' in parent and '[nH]' in canonical and 'O' in parent):return None
 if same_fp:
  if parent==canonical or not Chem.MolFromSmiles(parent).HasSubstructMatch(patt) or not Chem.MolFromSmiles(canonical).HasSubstructMatch(catt):return None
 p=uncharger.uncharge(std.FragmentParent(std.DisconnectOrganometallics(std.Cleanup(Chem.MolFromSmiles(src)))))
 c=te.Canonicalize(p)
 for m in [p,c]:Chem.SanitizeMol(m)
 assert Chem.MolToSmiles(p)==parent and Chem.MolToSmiles(c)==canonical
 assert [(a.GetAtomicNum(),a.GetIsotope()) for a in p.GetAtoms()]==[(a.GetAtomicNum(),a.GetIsotope()) for a in c.GetAtoms()]
 dh={i:b.GetTotalNumHs()-a.GetTotalNumHs() for i,(a,b) in enumerate(zip(p.GetAtoms(),c.GetAtoms())) if b.GetTotalNumHs()!=a.GetTotalNumHs()}
 label='|'.join(f'{p.GetAtomWithIdx(i).GetSymbol()}{i+1}:{delta:+d}' for i,delta in sorted(dh.items()))
 if sorted(dh.values())!=[-1,1]:return None if same_fp else (label,'complex',0,'')
 # The SMARTS use the same atom order. The only loss and gain are at positions 2 and 4 (zero-based).
 sameatoms=set(p.GetSubstructMatches(patt,uniquify=False)) & set(c.GetSubstructMatches(catt,uniquify=False))
 exact=sorted(ids for ids in sameatoms if dh=={ids[2]:-1,ids[4]:1})
 if not exact and same_fp:return None
 r=sorted(set(len(r) for r in p.GetRingInfo().AtomRings() if set(dh).issubset(r)))
 return label,('ring_'+'_'.join(map(str,r)) if r else 'no_shared_ring'),int(len(exact)>0),'|'.join(str(i+1) for i in exact[0]) if exact else ''
def main():
 v=structures()
 vs=v[(~v.same_fp) | (v.parent.ne(v.canonical)&v.parent.str.contains('[nH]',regex=False)&v.canonical.str.contains('[nH]',regex=False))].copy()
 with ProcessPoolExecutor(max_workers=int(os.environ.get('NWORKERS',6))) as pool:
  res=list(pool.map(local,vs[['source_smiles','parent','canonical','same_fp']].itertuples(index=False,name=None),chunksize=48))
 a=vs[[*KEY,'same_fp']].copy()
 a[['delta_H','centre','fused_pair','core_atom_ids']]=pd.DataFrame([r if r is not None else ('','',0,'') for r in res],index=vs.index)
 a=a[a.centre.ne('')].copy()
 assert (~a.same_fp).sum()==(~v.same_fp).sum()
 assert not a.same_fp.any(),'Inspect same-fingerprint motif matches before reporting'
 f=pd.read_csv(HERE/'features.csv.gz')
 q=queries().merge(f,on=KEY,validate='1:1')
 a=a.merge(q,on=KEY,how='left',validate='1:1')
 hit=a[a.fused_pair.eq(1)]
 assert hit[hit.hshift.notna()].hshift.eq('aromatic_N-N').all()
 save(a[KEY+['delta_H','centre','fused_pair','core_atom_ids']],'centres.csv.gz')
 rows=[]
 for (s,assay),x in hit.groupby(['series','assay']):
  v=x[x.unique_first.eq(1)]
  w=v[v.available.eq(1)]
  assert w.hshift.eq('aromatic_N-N').all()
  rows.append(dict(series=s,assay=assay,registrations=len(x),active=x.hshift.notna().sum(),unique_first=len(v),active_change=v.active_change.sum(),informative=len(w),scaffolds=w.scaffold.nunique(),generic=w.generic.nunique(),hkey_agree=w.same_key.sum(),P_only=(w.better_P>w.better_C).sum(),C_only=(w.better_C>w.better_P).sum(),both_hit=(w.better_P&w.better_C).sum() if w.better_P.dtype==int else ((w.better_P==1)&(w.better_C==1)).sum(),both_miss=((w.better_P==0)&(w.better_C==0)).sum(),switches=w.switch.sum(),affected_scaffolds=w[w.switch.eq(1)].scaffold.nunique(),affected_generic=w[w.switch.eq(1)].generic.nunique(),switches_without_cutoff_tie=w[w.clear10.eq(1)].switch.sum(),P_smarts=P,C_smarts=C))
 z=pd.DataFrame(rows)
 save(z,'local_pair.csv')
 print(z.to_string(index=False))
 sub=a.query('unique_first==1 and available==1 and arom_nn==1')
 print(sub.groupby(['series','centre']).switch.agg(['sum','size']))
if __name__=='__main__':main()
