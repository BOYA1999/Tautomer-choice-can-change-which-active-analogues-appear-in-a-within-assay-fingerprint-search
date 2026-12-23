"""Independent checks from registration IDs, bit counts and conditional sampling probabilities."""
from pathlib import Path
import sys,zipfile,io,math
from collections import Counter
import numpy as np,pandas as pd
from rdkit import Chem,RDLogger,DataStructs
from rdkit.Chem import rdFingerprintGenerator
from functools import lru_cache
RDLogger.DisableLog('rdApp.*')
import os
here=Path(os.environ['R5_ROOT'])/'decision'
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
@lru_cache(None)
def bits(s):
    m=Chem.MolFromSmiles(s);Chem.RemoveStereochemistry(m)
    return int.from_bytes(DataStructs.BitVectToBinaryText(gen.GetFingerprint(m)),'little')
def mapped(s,raw):
    m=Chem.MolFromSmiles(s)
    h={a.GetAtomMapNum():(a.GetSymbol(),a.GetTotalNumHs()) for a in m.GetAtoms()}
    assert len(h)==m.GetNumAtoms() and min(h)>0
    bonds={tuple(sorted((b.GetBeginAtom().GetAtomMapNum(),b.GetEndAtom().GetAtomMapNum()))) for b in m.GetBonds()}
    for a in m.GetAtoms():a.SetAtomMapNum(0)
    reference=Chem.MolFromSmiles(raw)
    # Source strings can carry annotation :0. Remove map attributes symmetrically only for this chemical-graph check.
    for a in reference.GetAtoms():a.SetAtomMapNum(0)
    assert Chem.MolToSmiles(m)==Chem.MolToSmiles(reference),(raw,Chem.MolToSmiles(m))
    return h,bonds
def check(path,archive):
    t=pd.read_csv(path/'chemistry.csv.gz').set_index('qid')
    s=pd.read_csv(path/'lists.csv.gz')
    r=pd.read_csv(path/'replacement.csv.gz',keep_default_na=False)
    lookup={k:v for k,v in s.groupby(['qid','side'])}
    aa=dict(np.load(here/'inputs/top20_eligible.npz'))
    assert len(t)>0 and len(s)==36*len(t) and len(r)==12*len(t)
    count=0
    for x in t.itertuples():
        h,b=mapped(x.mapped_parent,x.parent);j,c=mapped(x.mapped_canonical,x.canonical)
        assert b==c and h.keys()==j.keys() and all(h[k][0]==j[k][0] for k in h)
        report='|'.join(f'{h[k][0]}{k}:{j[k][1]-h[k][1]:+}' for k in sorted(h) if h[k][1]!=j[k][1])
        assert report==x.delta_H
    print('Mapped structures and hydrogen changes verified for',len(t),'pairs.',flush=True)
    with zipfile.ZipFile(archive) as z:
        for ser,f in [('patent','external/evidence/patent_structures.csv.gz'),('initial','results/structures.csv'),('additional','results/repeat/structures.csv')]:
            db=pd.read_csv(io.BytesIO(z.read(f)),compression='gzip' if f.endswith('.gz') else None,low_memory=False)
            if 'reason' in db:db=db[db.reason.eq('kept')]
            for aid,w in t[t.series.eq(ser)].groupby('assay'):
                g=db[db.assay.eq(aid)].sort_values('compound',key=lambda x:x.str[6:].astype(int)).reset_index(drop=True)
                idx=g.compound.to_numpy();v=g.nM.to_numpy();orig=g.source_block.to_numpy();ach=g.achiral.to_numpy()
                lib=[bits(st) for st in ach];pos={cid:i for i,cid in enumerate(idx)}
                for i,x in w.iterrows():
                    u=pos[x['query']]
                    assert x.nM==v[u] and x.canonical==ach[u]
                    valid={a for a in range(len(v)) if orig[u]!=orig[a] and ach[u]!=ach[a]}
                    wins={a for a in valid if v[a]*10<=v[u]+1e-10}
                    assert len(wins)==x.opportunities and len(valid)==x.candidates
                    for side,smile,jj in [('P',x.parent,0),('C',x.canonical,1)]:
                        query=bits(smile)
                        score={a:(query&lib[a]).bit_count()/(query|lib[a]).bit_count() for a in valid}
                        order=sorted(valid,key=lambda a:(-score[a],a))[:20]
                        assert list(aa['ECFP4'][i,jj])==order
                        for k,group in lookup[i,side].groupby('k'):
                            n=int(k)//5
                            core=set(order[:int(k)-n]);rest=valid-core
                            # Verify matching by multiplying the conditional miss factors one draw at a time.
                            labels={a:min(19,int(score[a]*20+1e-10)) for a in rest}
                            total=Counter(labels.values());good=Counter(labels[a] for a in rest&wins)
                            for y in group.itertuples():
                                added=[pos[cid] for cid in y.selected.split('|')]
                                rr=aa['ECFP4'][i,1-jj] if y.method=='OtherForm' else aa[y.method][i,jj]
                                assert added==[int(a) for a in rr if a not in core][:n]
                                assert int(bool(wins.intersection(core.union(added))))==y.hit
                                assert bool(wins.intersection(order[:k]))==bool(y.base)
                                assert y.gain-y.loss==y.hit-y.base
                                used=Counter();p=0.0 if wins&core else 1.0
                                for a in added:
                                    b=labels[a];den=total[b]-used[b]
                                    p*=max(0.,1-good[b]/den)
                                    used[b]+=1
                                assert abs(1-p-y.matched)<1e-10
                                count+=1
            print(ser,'verified',flush=True)
    assert count==len(s)
    for x in r.itertuples():
        ref=set(x.ref_ids.split('|'))-{''};sel=set(x.selected_ids.split('|'))-{''}
        assert (len(ref),len(sel),len(ref&sel),len(sel-ref),len(ref-sel))==(x.n_ref,x.n_selected,x.kept,x.new,x.dropped)
        assert (x.gain,x.loss)==(bool(sel) and not ref,bool(ref) and not sel)
    print(count,'ordered decisions and matched expectations,',len(r),'complete-list changes checked.')
if __name__=='__main__':check(Path(sys.argv[1]),Path(sys.argv[2]))
