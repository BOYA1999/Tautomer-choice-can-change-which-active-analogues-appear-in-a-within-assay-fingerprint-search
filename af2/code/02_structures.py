"""Prepare and document retrieval structures. Uses the original benchmark archive."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, zipfile, hashlib
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors, rdFingerprintGenerator
import lib_core as chem
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def prepare(s):
    RDLogger.DisableLog('rdApp.*')
    try:
        m=Chem.MolFromSmiles(s)
        p=chem.standardize_mol(m,tautomer=False)
        q=chem.standardize_mol(m,tautomer=True)
        if p is None or q is None:return None
        a,b=Chem.MolToSmiles(p),Chem.MolToSmiles(q)
        assert rdMolDescriptors.CalcMolFormula(p)==rdMolDescriptors.CalcMolFormula(q)
        assert Chem.GetFormalCharge(p)==Chem.GetFormalCharge(q)
        x,y=Chem.MolToInchiKey(p),Chem.MolToInchiKey(q)
        c=Chem.Mol(q)
        Chem.RemoveStereochemistry(c)
        return dict(parent=a,canonical=b,achiral=Chem.MolToSmiles(c),p_key=x,c_key=y,
           same_key=x==y and bool(x),same_block=x[:14]==y[:14] and bool(x),
           same_fp=FP.GetFingerprint(p)==FP.GetFingerprint(q),
           supplied_is_parent=Chem.MolToSmiles(m)==a)
    except (RuntimeError,ValueError,TypeError):
        return None
def main(reserve=None):
    cli=argparse.ArgumentParser()
    cli.add_argument('--archive',type=Path,default=ROOT/'inputs/benchmark.zip')
    cli.add_argument('--jobs',type=int,default=6)
    args=cli.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        for line in z.read('SHA256SUMS.txt').decode().splitlines():
            hexd,name=line.split('  ',1)
            assert hashlib.sha256(z.read(name)).hexdigest()==hexd
        read=lambda name:pd.read_csv(z.open('results/'+name+'.csv'))
        pairs,bg,extras=map(read,['cross_pairs','cross_background','cross_additional_candidates'])
        old=set(pairs.block)|set(bg.query('standardizable==1').standard_inchi_key.str[:14])|set(extras.block)
        assert not pairs.empty and pairs.lib_pos.is_unique
    v=pd.read_csv(R/'measurements.csv')
    panels=pd.read_csv(R/'assay_selection.csv').query('selected')
    g=v.groupby(['assay','target','endpoint','molregno','compound','ikey','source_smiles'],as_index=False,dropna=False).nM.median()
    assert len(g)==panels.n.sum()
    g=g.merge(panels[['assay','endpoint','set']],on=['assay','endpoint'],validate='many_to_one')
    g['source_block']=g.ikey.str[:14]
    g['reason']='kept'
    g.loc[g.source_block.isin(old),'reason']='original_index'
    g.loc[g.source_smiles.isna()|g.source_block.isna(),'reason']='missing_structure'
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        details=list(pool.map(prepare,g.source_smiles,chunksize=40))
    g=pd.concat([g,pd.DataFrame([d or {} for d in details])],axis=1)
    g.loc[g.parent.isna()&g.reason.eq('kept'),'reason']='preparation_failed'
    mask=g.reason.eq('kept')
    A=g[mask&g.set.eq('A')] if reserve is None else reserve
    source=set(A.source_block)
    keys=source|set(A.p_key.str[:14])|set(A.c_key.str[:14])
    overlap=g.source_block.isin(keys)|g.p_key.str[:14].isin(keys)|g.c_key.str[:14].isin(keys)|g.achiral.isin(set(A.achiral))
    if reserve is None:
        g.loc[mask & (g.set=='B') & overlap,'reason']='overlap_with_A'
    else:
        g.loc[mask & overlap,'reason']='overlap_with_AB'
        assert g[mask & ~overlap].groupby('assay').size().min()>=12
    g=g.sort_values(['set','assay','molregno'])
    g.to_csv(R/'structures.csv',index=False)
    for name,d in g.groupby('set'):
        print(name,'input',len(d),'exclusions',d.reason.value_counts().to_dict(),flush=True)
        t=d[d.reason=='kept']
        print('retained panels',t.assay.nunique(),'smallest',t.groupby('assay').size().min(),'queries',t.nM.le(1000).sum())
        print('activity query structural counts', t.query('nM<=1000').groupby(['same_fp','same_key']).size().to_dict())
if __name__=='__main__':main()
