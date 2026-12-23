"""Recompute all four top-ranked sets with independent bit counts and compare them with 05_rank."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys
from rdkit import Chem,RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize as std
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
B=Path(__file__).resolve().parent
E=B/'evidence'
F=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def bits(s):return sum(1<<idx for idx in F.GetFingerprint(Chem.MolFromSmiles(s)).GetOnBits())
def sim(x,y):return (x&y).bit_count()/(x|y).bit_count()
def main():
 d=pd.read_csv(E/'patent_structures.csv.gz').sort_values('mid')
 out=pd.read_csv(E/'patent_rankings.csv.gz').set_index('query',drop=False)
 checks=0;kc=[];st=[]
 for ag,g in d.groupby('assay'):
  g=g.reset_index(drop=True)
  f={k:[bits(s) for s in g[l]] for k,l in [('P','parent'),('C','canonical')]}
  keys=g.source_block.tolist();achs=g.achiral.tolist();comp=g.compound.tolist();pot=g.nM.tolist()
  for i,w in enumerate(g.itertuples()):
   if w.nM>1000:continue
   u=out.loc[w.compound]
   elig=[j for j in range(len(g)) if keys[i]!=keys[j] and achs[i]!=achs[j]]
   ten=lambda L:int(any(10*pot[j]<=pot[i]+1e-10 for j in L))
   common=True
   for a in ['C','P']:
    both=True
    ranks={};filt={}
    for q in ['C','P']:
     x=f[q][i]
     t=[sim(x,y) for y in f[a]]
     unique=(sum(v>=t[i] for v in t)==1)
     both&=unique
     common&=unique and t[i]>=.5
     assert unique==u['unique_'+q.lower()+a.lower()]
     ordered=sorted(elig,key=lambda j:(-t[j],int(comp[j][6:])))
     ranks[q]=ordered
     filt[q]=[j for j in ordered[:10] if t[j]>=.50]
     if a=='C' and w.mid==730884:
      for rank,j in enumerate(ordered):
       kc.append([q,comp[j],rank+1,t[j],pot[j]])
     checks+=1
    if a=='C':
     assert both==u.unique_first
     union=set(ranks['P'][:10]+ranks['C'][:10])
     assert len(union)==10+u.extra and ten(union)==u.U
     assert u.active_change==int({j for j in ranks['P'][:10] if pot[j]<=1000}!={j for j in ranks['C'][:10] if pot[j]<=1000})
     for q in ['P','C']:
      items=ranks[q][:len(union)]
      assert '|'.join(comp[j] for j in items)==u[q+'_ids'] and ten(items)==u['extend_'+q]
    n=min(map(len,filt.values()))
    for q in ('P','C'):
     end='matched' if q==a else 'other'
     assert ten(ranks[q][:10])==u[a+'_fixed_'+end] and ten(filt[q])==u[a+'_filter_'+end] and ten(filt[q][:n])==u[a+'_equal_'+end]
   assert int(common)==u.common
   if u.unique_first and u.fp_changed:
    t=std.TautomerEnumerator();t.SetMaxTautomers(256);t.SetMaxTransforms(1000)
    p,c=map(Chem.MolFromSmiles,[w.parent,w.canonical])
    def reaches(m,s):return s in {Chem.MolToSmiles(x) for x in t.Enumerate(m)}
    assert Chem.GetFormalCharge(p)==Chem.GetFormalCharge(c) and rdMolDescriptors.CalcMolFormula(p)==rdMolDescriptors.CalcMolFormula(c)
    st.append(dict(query=w.compound,assay=ag,same_key=int(w.same_key),clear10=u.clear10,active_change=u.active_change,switch=u.switch,
       mutual=int(reaches(c,w.parent) and reaches(p,w.canonical)),no_stereo=int(not any(x in (w.parent+w.canonical) for x in ['@','/','\\']))))
  if len(st)>0 and checks%2000<50:print(checks,flush=True)
 m=pd.DataFrame(st)
 m.to_csv(E/'identity_checks.csv',index=False)
 print(m.groupby(['same_key','mutual','no_stereo']).agg(n=('switch','size'),changes=('active_change','sum'),switches=('switch','sum')))
 assert checks==4*len(out)>0
 a=pd.DataFrame(kc,columns=['form','analogue','rank','Tanimoto','Ki_nM'])
 assert not a.empty
 a.to_csv(E/'KAT5_ranks.csv',index=False)
 (E/'ranking_check.json').write_text(json.dumps(dict(checks=checks,queries=len(out),panels=d.panel.nunique(),fingerprint_changed_unique_first=len(st),method='integer set-bit intersection, union and explicit ranking'),indent=2))
 print('Checked',checks,'ordered lists',flush=True)
if __name__=='__main__':main()