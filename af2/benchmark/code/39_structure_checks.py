"""Check charge variants, stored input IDs, capped scaffold denominators and the sampled medoid."""
import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

import lib_core as chem

ROOT=Path(__file__).resolve().parents[1]


def sampled_medoid(family,n_family):
    ids=np.sort(np.random.default_rng(0).choice(len(n_family),20_000,replace=False))
    matches, multi_matches, multi_total = 0,0,0
    lut=np.array([x.bit_count() for x in range(256)],dtype=np.uint8)
    for start in range(0,len(ids),500):
        ix=ids[start:start+500]
        bits=family[ix,:5]
        sizes=np.minimum(5,n_family[ix])
        scores=np.zeros((len(ix),5),dtype=np.float32)
        for j in range(5):
            for k in range(j+1,5):
                inter=lut[bits[:,j]&bits[:,k]].sum(1)
                union=lut[bits[:,j]|bits[:,k]].sum(1)
                similarity=np.divide(inter,union,out=np.zeros(len(ix)),where=union>0).astype(np.float32)
                similarity*= sizes>k
                scores[:,j]+=similarity
                scores[:,k]+=similarity
        scores/=sizes[:,None]
        scores[np.arange(5)[None,:]>=sizes[:,None]]=-1
        first=scores.argmax(axis=1)==0
        multi=sizes>1
        matches+=int(first.sum());multi_total+=int(multi.sum());multi_matches+=int(first[multi].sum())
    return dict(total=len(ids),canonical=matches,multi=multi_total,canonical_multi=multi_matches)


def main():
    data,res=ROOT/'data',ROOT/'results'
    with (data/'subset_membership.csv').open() as f:
        query={int(r['dedup_idx']):int(r['lib_pos']) for r in csv.DictReader(f) if int(r['is_query'])}
    with (res/'paired_preprocessing.csv').open() as f:
        timed={int(r['lib_pos']):r for r in csv.DictReader(f)}
    counts={'charge':0,'salt':0}
    checked=0
    te=chem.new_tautomer_enumerator()
    with (data/'lib_moses.csv').open() as handle:
        for row in csv.DictReader(handle):
            idx=int(row['idx'])
            if idx not in query:continue
            pos=query[idx]
            original=Chem.MolFromSmiles(row['std_smiles'])
            variants=chem.make_variants(original,te,row['std_smiles'])
            for name in counts:
                if variants[name] is None:continue
                m=Chem.MolFromSmiles(variants[name])
                org=max(Chem.GetMolFrags(m,asMols=True),key=lambda v:v.GetNumHeavyAtoms())
                charge=Chem.GetFormalCharge(org)-Chem.GetFormalCharge(original)
                hydrogen=sum(a.GetTotalNumHs() for a in org.GetAtoms())-sum(a.GetTotalNumHs() for a in original.GetAtoms())
                assert abs(charge)==1 and charge==hydrogen and Descriptors.NumRadicalElectrons(org)==0,(name,pos)
                counts[name]+=1
            if variants['tautomer'] is not None:
                assert timed[pos]['raw_input']==variants['tautomer'],pos
                family=chem.family_smiles(Chem.MolFromSmiles(variants['tautomer']),te=te,cap=16)
                assert len(family)==int(timed[pos]['input_family']),pos
                checked+=1
    assert checked==len(timed)
    scaffolds=np.load(data/'scaffold_ids.npy')
    pop=np.bincount(scaffolds)
    groups={}
    for name,ids in [('all',list(query.values())),('tautomer',list(timed))]:
        mates=pop[scaffolds[ids]]-1
        groups[name]=dict(queries=len(ids),with_mate=int(sum(mates>0)),gt10=int(sum(mates>10)),ge10=int(sum(mates>=10)))
    with np.load(data/'fp/ecfp4.npz') as f:
        medoid=sampled_medoid(f['fam'],f['n_fam'])
    result=dict(verified_variants=counts,verified_timing_input_ids=checked,scaffold_query_counts=groups,ecfp4_medoid_sample_k5=medoid)
    (res/'structure_checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(result)


if __name__=='__main__':
    main()
