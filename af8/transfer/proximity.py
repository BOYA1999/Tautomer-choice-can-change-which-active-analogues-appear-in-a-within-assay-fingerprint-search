"""Sensitivity to close neighbours of each patent query in all ChEMBL reference registrations."""
from pathlib import Path
from zipfile import ZipFile
import pandas as pd, numpy as np, os
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator as G
B=Path(__file__).resolve().parent
D=Path(os.environ['SUBMISSION'])
gen=G.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def read(z,k):
 return pd.read_csv(z.open(k),compression='gzip' if k.endswith('.gz') else None)
with ZipFile(D/'Additional_file_2.zip') as z:
 src=pd.concat([read(z,k).query("reason=='kept'") for k in ['results/structures.csv','results/repeat/structures.csv']])
 orig=read(z,'external/evidence/patent_structures.csv.gz')
with ZipFile(D/'Additional_file_6.zip') as z:
 late=read(z,'R10_work/output/patent_structures.csv.gz')
 more=read(z,'R11_work/extension/output/patent_structures.csv.gz')
e=pd.read_csv(B.parent/'edge/features.csv.gz')
t=e[e.fp_changed.eq(1)&e.series.isin(['patent','heldout','extension'])][['series','assay','query']]
t=t.merge(pd.concat([orig,late,more]).rename(columns={'compound':'query'})[['assay','query','achiral']],on=['assay','query'],how='left',validate='1:1')
assert not src.empty and not t.empty and t.achiral.notna().all()
def f(sm):
 m=Chem.MolFromSmiles(sm)
 return gen.GetFingerprint(m)
ref=[f(sm) for sm in src.achiral]
codes=src.compound.to_numpy()
def best(s):
 sim=np.array(DataStructs.BulkTanimotoSimilarity(f(s),ref));i=sim.argmax()
 return sim[i],codes[i]
t['max_tanimoto'],t['nearest_chembl']=zip(*(best(s) for s in t.achiral))
t.drop(columns='achiral').to_csv(B/'proximity.csv',index=False,float_format='%.10g')
print(t.groupby('series').max_tanimoto.describe())
