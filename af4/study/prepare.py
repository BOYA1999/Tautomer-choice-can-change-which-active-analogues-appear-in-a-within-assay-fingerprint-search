"""Derive the common inputs from the selected AF2 members without reselecting panels."""
from pathlib import Path
import os,sys,hashlib,json
import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from concurrent.futures import ProcessPoolExecutor
RDLogger.DisableLog('rdApp.*')
home=Path(__file__).resolve().parent
work=Path(os.environ.get('R5_ROOT',home.parent)).resolve()
root=work/'r4'; out=work/'run'; cache=work/'cache'; models=work/'models'
series=['initial','additional','patent']
main=['ECFP4','ECFP6','MACCS','ChemBERTa','MoLFormer']
extra=['ChemAtom','ChemMean','MolCore','TokenCount']
fpnames=main[:3]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def csv(d,f):
    d.to_csv(f,index=False,lineterminator='\n',float_format='%.11g')
def clean(s):
    m=Chem.MolFromSmiles(s);Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m,canonical=True)
def prepare():
    out.mkdir(exist_ok=True);cache.mkdir(exist_ok=True)
    # replay.py checks the complete input archive before reading the selected tables.
    sets=[]
    for co in series:
        if co=='patent':d=pd.read_csv(root/'external/evidence/patent_structures.csv.gz')
        else:d=pd.read_csv(root/'results'/('repeat' if co=='additional' else '')/'structures.csv').query("reason=='kept'").copy()
        d['series']=co
        d['cid']=d.compound.str[6:].astype(int)
        d['new_target']=d.get('new_target',0)
        d['conservative']=d.get('conservative',0)
        d=d.sort_values(['assay','cid'])
        print(co,d.shape,d.assay.nunique(),d.set.unique(),int((d.nM<=1000).sum()),flush=True)
        sets.append(d[['series','assay','set','compound','cid','endpoint','nM','source_block','parent','canonical','achiral','same_key','same_block','new_target','conservative']])
    d=pd.concat(sets,ignore_index=True)
    assert len(d)>0 and not d[['series','assay','cid']].duplicated().any()
    assert not d.isna().any().any(),d.isna().sum().to_dict()
    smi=sorted(set(d.parent)|set(d.canonical))
    with ProcessPoolExecutor(max_workers=5) as e:
        mapping=dict(zip(smi,e.map(clean,smi,chunksize=200)))
    d['P']=d.parent.map(mapping);d['C']=d.canonical.map(mapping)
    n=(d.C!=d.achiral).sum()
    print('Regenerated canonical discrepancy',n,flush=True)
    assert n==0
    d['diff']=(d.P!=d.C).astype(int)
    ss=sorted(set(d.C)|set(d.loc[d.nM<=1000,'P']))
    idx={s:i for i,s in enumerate(ss)}
    d['pi']=d.P.map(idx).fillna(-1).astype(int);d['ci']=d.C.map(idx)
    print('unique strings',len(ss),'longest',max(map(len,ss)))
    print(d[d.nM<=1000].groupby('series')['diff'].agg(['sum','size']))
    pd.DataFrame({'smiles':ss}).to_csv(cache/'strings.csv',index=False,lineterminator='\n')
    d.to_csv(cache/'records.csv',index=False,lineterminator='\n')
if __name__=='__main__':prepare()
