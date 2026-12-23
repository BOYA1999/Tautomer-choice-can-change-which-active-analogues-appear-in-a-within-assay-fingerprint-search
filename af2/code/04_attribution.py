"""Check the original generated and deposited pairs without a new data download."""
from pathlib import Path
import argparse, zipfile, json
import pandas as pd
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator,rdMolDescriptors
import lib_core as chem
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
fp=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def f(s):return fp.GetFingerprint(Chem.MolFromSmiles(s))
def main():
    RDLogger.DisableLog('rdApp.*')
    cli=argparse.ArgumentParser()
    cli.add_argument('--archive',type=Path,default=ROOT/'inputs/benchmark.zip')
    args=cli.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        read=lambda name:pd.read_csv(z.open('results/'+name+'.csv'))
        d=read('deposited_neighbours').query('index=="all_candidates"').merge(read('cross_pairs'),on=['lib_pos','chembl_id','raw_identical'],validate='one_to_one')
        controlled=read('controlled_drawing_details').merge(read('matched_preprocessing_per_query'),on='lib_pos',validate='one_to_one')
        bg=read('cross_background').query('standardizable==1 and shares_partner_id==0')
        extra=read('cross_additional_candidates')
        pairs=read('cross_pairs')
        inputs=read('paired_preprocessing')
        members=pd.read_csv(z.open('data/subset_membership.csv'))
    assert not controlled.empty and len(d)==len(pairs)
    data=controlled.merge(inputs[['lib_pos','raw_input','input_family']],on='lib_pos').merge(members[['lib_pos','raw_smiles']],on='lib_pos')
    # Only fingerprint-discordant C cases can account for residual list turnover.
    finer=[]
    for row in data[~data.C_fp_equal_canonical].itertuples():
        a=chem.standardize_mol(Chem.MolFromSmiles(row.raw_smiles),tautomer=False)
        b=chem.standardize_mol(Chem.MolFromSmiles(row.raw_input),tautomer=False)
        fixed=chem.new_tautomer_enumerator(16).Canonicalize(a)
        assert Chem.MolToInchiKey(fixed)==row.canonical_key
        item=dict(lib_pos=row.lib_pos,unique=row.B_unique_both,replaced=row.C_replaced,input_family=row.input_family)
        for lim in (16,64,256):
            te=chem.new_tautomer_enumerator(lim)
            x,y=te.Canonicalize(a),te.Canonicalize(b)
            item['same_'+str(lim)]=fp.GetFingerprint(x)==fp.GetFingerprint(y)
            item['query_matches_fixed_'+str(lim)]=fp.GetFingerprint(y)==fp.GetFingerprint(fixed)
            item['original_matches_fixed_'+str(lim)]=fp.GetFingerprint(x)==fp.GetFingerprint(fixed)
            item['enum_reference_'+str(lim)]=str(te.Enumerate(a).status)
            item['enum_alt_'+str(lim)]=str(te.Enumerate(b).status)
        finer.append(item)
    residual=pd.DataFrame(finer)
    assert not residual.same_16.any()
    residual.to_csv(R/'residual_mismatches.csv',index=False)
    controlled.to_csv(R/'controlled_checks.csv',index=False)
    print('Residuals',residual.groupby('unique')[['same_64','same_256','query_matches_fixed_256','original_matches_fixed_256','replaced']].sum().to_string())
    print(residual.groupby(['enum_reference_16','enum_alt_16']).size())
    te=chem.new_tautomer_enumerator(256)
    def has_stereo(m):
        return any(int(x.GetChiralTag())!=0 for x in m.GetAtoms()) or any(int(b.GetStereo())!=0 for b in m.GetBonds())
    def reachable(x,y):
        t=Chem.MolToSmiles(y)
        return any(Chem.MolToSmiles(m)==t for m in te.Enumerate(x))
    records=[]
    for row in d.itertuples():
        item=dict(chembl_id=row.chembl_id,lib_pos=row.lib_pos,unique=(row.z_worst==1 and row.c_worst==1),
                  clear=row.z_cutoff_tied==row.c_cutoff_tied==0,raw_identical=row.raw_identical,
                  same_fp=row.identical_fp,replaced=row.replaced,strict=False)
        # Equal canonical SMILES cannot be two distinct tautomers.
        if not row.raw_identical:
            x,y=Chem.MolFromSmiles(row.z_raw),Chem.MolFromSmiles(row.c_raw)
            def same_key(a,b):
                k=Chem.MolToInchiKey(a)
                return bool(k) and k==Chem.MolToInchiKey(b)
            matched=(len(Chem.GetMolFrags(x))==len(Chem.GetMolFrags(y))==1 and
                same_key(x,y) and not has_stereo(x) and not has_stereo(y) and
                rdMolDescriptors.CalcMolFormula(x)==rdMolDescriptors.CalcMolFormula(y) and
                Chem.GetFormalCharge(x)==Chem.GetFormalCharge(y) and
                Chem.MolToSmiles(x)!=Chem.MolToSmiles(y))
            item['strict']=bool(matched and reachable(x,y) and reachable(y,x))
        item['std_same_fp']=row.z_std==row.c_std or f(row.z_std)==f(row.c_std)
        records.append(item)
    result=pd.DataFrame(records)
    result['std_replaced']=0
    different=result[~result.std_same_fp]
    if len(different):
        lib=[f(s) for s in list(pairs.c_std)+list(bg.std_smiles)+list(extra.standardized_smiles)]
        assert len(lib)==len(pairs)+len(bg)+len(extra)
        own={cid:i for i,cid in enumerate(pairs.chembl_id)}
        def top(s,i):
            a=np.array(DataStructs.BulkTanimotoSimilarity(f(s),lib))
            a[i]=-1
            return set(np.argsort(-a,kind='stable')[:10])
        for j in different.index:
            q=d.loc[j];i=own[q.chembl_id]
            result.loc[j,'std_replaced']=10-len(top(q.z_std,i)&top(q.c_std,i))
    result.to_csv(R/'deposited_checks.csv',index=False)
    for nm,t in [('all pairs',result),('unique',result[result.unique]),('strict',result[result.strict]),('unique strict',result[result.unique&result.strict]),('unique strict clear',result[result.unique&result.strict&result.clear])]:
        print(nm,len(t),'raw changes',int(t.replaced.gt(0).sum()),'mean',t.replaced.mean(),'total',t.replaced.sum(),'post',t.std_replaced.sum(),'std same fp',t.std_same_fp.sum())
if __name__=='__main__':main()
