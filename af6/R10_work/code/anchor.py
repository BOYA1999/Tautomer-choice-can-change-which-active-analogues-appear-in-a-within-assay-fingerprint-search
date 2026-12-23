"""Sensitivity to ambiguous source labels, discordant replicates and repeated structures."""
from pathlib import Path
import pandas as pd, numpy as np
from rdkit import Chem,DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
B=Path(__file__).resolve().parents[1];O=B/'output'
r=pd.read_csv(B/'metrics/run/records.csv').query("eaid=='12293_1'").sort_values('cid')
p=pd.read_csv(B/'provenance/NLRP3_check.csv')
gen=GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
f={sm:gen.GetFingerprint(Chem.MolFromSmiles(sm)) for sm in set(r.P)|set(r.C)}
bad=set(p.loc[p.example_evidence.ne('single_example_label'),'mid'])
dup=set(r.loc[r.achiral.duplicated(keep=False),'cid'])
conf=set(r.loc[r.multi_value,'cid'])
summary=[];rows=[]
for name,drop in [('as_recorded',set()),('no_conflicting_replicates',conf),('unique_labels',bad),('labels_and_replicates',bad|conf),('labels_replicates_and_unique_structures',bad|conf|dup)]:
 d=r[~r.cid.isin(drop)].reset_index(drop=True)
 lib=[f[s] for s in d.C]
 for i,q in d[d['query']].iterrows():
  a=d.source_block.ne(q.source_block)&d.achiral.ne(q.achiral)
  nm=d.nM.values;idx=d.cid.values
  x=dict(filter=name,registrations=len(d),cid=q.cid,available=int((nm[a]*10<=q.nM+1e-10).any()))
  acts=[];u=True
  for h in 'PC':
   sim=np.array(DataStructs.BulkTanimotoSimilarity(f[q[h]],lib))
   u&=(sim>=sim[i]).sum()==1
   j=np.flatnonzero(a);ids=j[np.argsort(-sim[j],kind='stable')[:10]]
   x[h+'_hit']=int(nm[ids].min()*10<=q.nM+1e-10)
   x[h+'_best']=nm[ids].min()
   acts.append(set(idx[ids][nm[ids]<=1000]))
  x.update(primary=int(u),changed=int(acts[0]!=acts[1]),switch=int(x['P_hit']!=x['C_hit']))
  rows.append(x)
 t=pd.DataFrame([x for x in rows if x['filter']==name and x['primary']])
 summary.append(dict(filter=name,registrations=len(d),active=int(d['query'].sum()),primary=len(t),changed=t.changed.sum(),switches=t.switch.sum(),ids='|'.join(t.loc[t.switch.eq(1),'cid'].astype(str))))
df=pd.DataFrame(summary);print(df.to_string(index=False))
df.to_csv(O/'NLRP3_sensitivity.csv',index=False);pd.DataFrame(rows).to_csv(O/'NLRP3_query_sensitivity.csv.gz',index=False)
