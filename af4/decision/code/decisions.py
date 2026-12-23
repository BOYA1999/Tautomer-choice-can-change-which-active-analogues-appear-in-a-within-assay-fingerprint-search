"""Recreate a fixed-budget comparison with an exact conditional random reference."""
from pathlib import Path
from functools import lru_cache
import os,hashlib,zipfile,io,argparse,math
import numpy as np
import pandas as pd
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize as std
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
import os
here=Path(os.environ['R5_ROOT'])/'decision'
used=['ECFP4','ECFP6','MACCS','ChemBERTa','MoLFormer']
names=['initial','additional','patent']
alt='OtherForm'
enum=std.TautomerEnumerator()
enum.SetMaxTautomers(16);enum.SetMaxTransforms(1000)
uncharger=std.Uncharger()
fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def save(t,p):
    opts=dict(index=False,float_format='%.13g',lineterminator='\n')
    if str(p).endswith('.gz'):opts.update(compression=dict(method='gzip',mtime=0))
    t.to_csv(p,**opts)
@lru_cache(None)
def fp(s):
    mol=Chem.MolFromSmiles(s);Chem.RemoveStereochemistry(mol)
    return fpgen.GetFingerprint(mol)
def describe(deposited,src,dst,archived):
    # Preserve the deposited atom order until canonicalization and verify both archived endpoints.
    mol=std.Cleanup(Chem.MolFromSmiles(deposited))
    mol=std.DisconnectOrganometallics(mol)
    mol=uncharger.uncharge(std.FragmentParent(mol))
    can=enum.Canonicalize(mol)
    Chem.SanitizeMol(mol);Chem.SanitizeMol(can)
    assert Chem.MolToSmiles(mol)==src and Chem.MolToSmiles(can)==archived
    for t in [mol,can]:Chem.RemoveStereochemistry(t)
    raw=Chem.MolToSmiles(mol,canonical=True)
    check=Chem.MolToSmiles(can,canonical=True)
    assert raw!=dst
    bonds=lambda m:sorted(tuple(sorted([b.GetBeginAtomIdx(),b.GetEndAtomIdx()])) for b in m.GetBonds())
    atoms=lambda m:[(a.GetAtomicNum(),a.GetIsotope()) for a in m.GetAtoms()]
    if atoms(mol)!=atoms(can) or bonds(mol)!=bonds(can) or check!=dst:
        raise ValueError('Unresolved atom alignment or incorrect canonical structure')
    delta=[];ar=True
    for i,a in enumerate(mol.GetAtoms()):
        c=can.GetAtomWithIdx(i);h=c.GetTotalNumHs()-a.GetTotalNumHs()
        if h:
            ar=ar and a.GetIsAromatic() and c.GetIsAromatic()
            delta.append((a.GetSymbol(),i,h))
    indices='|'.join(f'{symbol}{i+1}:{h:+}' for symbol,i,h in delta)
    for mm in (mol,can):
        for atom in mm.GetAtoms():atom.SetAtomMapNum(atom.GetIdx()+1)
    mapped=(Chem.MolToSmiles(mol),Chem.MolToSmiles(can))
    if sorted(x[2] for x in delta)!=[-1,1]:
        return 'multiple' if delta else 'no_net_H','other',indices,0,raw,*mapped
    el='-'.join(sorted(x[0] for x in delta))
    shared_ring=any(all(x[1] in r for x in delta) for r in mol.GetRingInfo().AtomRings())
    cls='aromatic_N-N' if ar and el=='N-N' else el
    return cls,'single',indices,int(shared_ring),raw,*mapped
def source(p,name):
    file={'initial':'results/structures.csv','additional':'results/repeat/structures.csv','patent':'external/evidence/patent_structures.csv.gz'}[name]
    g=pd.read_csv(io.BytesIO(p.read(file)),compression='gzip' if file.endswith('gz') else None,low_memory=False)
    if 'reason' in g.columns:g=g.loc[g.reason.eq('kept')]
    g=g.copy()
    g['reg']=g.compound.str.extract(r'(\d+)$')[0].astype(int)
    return g.sort_values(['assay','reg'])
def obtain(inputdir,cache,refresh,mask):
    path=here/'inputs'/'top20_eligible.npz'
    if cache:
        data={m:np.load(cache/(m+'_ranks.npz'),allow_pickle=False)['top'][mask] for m in used}
        if refresh:
            assert not path.exists()
            np.savez_compressed(path,**data)
    packed=dict(np.load(path,allow_pickle=False))
    if cache:
        for m in used:assert np.array_equal(packed[m],data[m]),m
    with np.load(inputdir/'top10.npz',allow_pickle=False) as old:
        for m in used:
            assert np.array_equal(old[m][mask],packed[m][:,:,:10]),m
    return packed
def groups(scores,remaining,is_hit,scale):
    # Last stratum includes a Tanimoto of 1. Exact uses the original double precision score.
    if scale is None:key=scores
    else:key=np.minimum(scale-1,np.floor(scores*scale+1e-10)).astype(int)
    labels,inv=np.unique(key[remaining],return_inverse=True)
    inv=inv.reshape(-1)
    pos=np.full(len(scores),-1,dtype=int);pos[remaining]=inv
    sizes=np.bincount(inv);yes=np.bincount(inv,weights=is_hit[remaining]).astype(int)
    sums=np.bincount(inv,weights=scores[remaining])
    return pos,sizes,yes,sums
def fail(N,M,t):
    if t==0:return 1.
    if N-M<t:return 0.
    return math.comb(int(N-M),int(t))/math.comb(int(N),int(t))
def match(stats,chosen,is_hit,early,exclude=False):
    pos,sizes,yes,sums=stats
    occupied={}
    for a in chosen:
        g=int(pos[a]);assert g>=0
        if g not in occupied:occupied[g]=[0,0]
        occupied[g][0]+=1;occupied[g][1]+=int(is_hit[a])
    prob=1.;mean=0;free=True
    for g,(t,w) in occupied.items():
        n=int(sizes[g]);m=int(yes[g]);assert n>=t and m>=w
        mean+=t*sums[g]/n
        free=free and (n>=2*t)
        if exclude:
            n-=t;m-=w
            if n<t:return np.nan,np.nan,False
        prob*=fail(n,m,t)
    return 1. if early else 1.-prob,mean/len(chosen),free
def ids(index,ll):
    return '|'.join(index[int(t)] for t in ll)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,default=here.parent.parent/'Additional_file_2.zip')
    ap.add_argument('--input',type=Path,default=here.parent/'run')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--cache',type=Path,help='Optional cache of a full frozen-encoder rebuild')
    ap.add_argument('--export',action='store_true',help=argparse.SUPPRESS)
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(a.archive.read_bytes()).hexdigest()=='f30d2938a200f226881219c3220da6bb96b3d2f70b1df03341eb6605d9ade568'
    all_q=pd.read_csv(a.input/'queries.csv.gz')
    mask=(all_q['diff'].eq(1)&all_q.available.eq(1)).values
    q=all_q.loc[mask].reset_index(drop=True)
    assert len(q)>0 and q.candidates.min()>=20
    ranked=obtain(a.input,a.cache,a.export,mask)
    structs=[];total=[];hybrid=[];edges=[]
    ties=dict(np.load(here/'inputs/ties.npz'))
    with zipfile.ZipFile(a.archive) as p:
        for co in names:
            df=source(p,co)
            sub=q[q.series.eq(co)]
            for aid,g in df[df.assay.isin(sub.assay)].groupby('assay'):
                g=g.reset_index(drop=True)
                index=g.compound.to_numpy();act=g.nM.to_numpy();src=g.source_block.to_numpy();ach=g.achiral.to_numpy()
                lib=[fp(s) for s in ach]
                for i,row in sub[sub.assay.eq(aid)].iterrows():
                    ix=np.flatnonzero(index==row.compound)
                    assert len(ix)==1
                    x=ix[0];assert act[x]==row.nM
                    eligible=(src!=src[x])&(ach!=ach[x])
                    is_hit=eligible&(act*10<=act[x]+1e-10)
                    assert is_hit.sum()==row.opportunities and eligible.sum()==row.candidates
                    desc=describe(g['smiles' if co=='patent' else 'source_smiles'].iloc[x],g.parent.iloc[x],ach[x],g.canonical.iloc[x])
                    info=dict(qid=i,series=co,assay=aid,block=row['set'],query=row.compound,nM=row.nM,opportunities=row.opportunities,candidates=row.candidates,chemistry=desc[0],first=row.ECFP4_u,common=row['unique'],same_key=int(row.same_key),collision=row.chem_collision)
                    structs.append(dict(**info,mode=desc[1],delta_H=desc[2],same_ring=desc[3],parent=desc[4],canonical=ach[x],mapped_parent=desc[5],mapped_canonical=desc[6],ecfp4_parent=row.ECFP4_hitP,ecfp4_canonical=row.ECFP4_hitC,clear10=row.ECFP4_clear))
                    for j,side in enumerate('PC'):
                        scores=np.asarray(DataStructs.BulkTanimotoSimilarity(fp(desc[4] if j==0 else ach[x]),lib))
                        cand=np.where(eligible)[0]
                        order=cand[np.argsort(-scores[cand],kind='stable')[:20]]
                        assert np.array_equal(order,ranked['ECFP4'][i,j])
                        opts={m:ranked[m][i,j].astype(int) for m in used}
                        opts[alt]=ranked['ECFP4'][i,1-j].astype(int)
                        for m,ll in opts.items():
                            assert len(set(ll))==20 and eligible[ll].all()
                            if m!=alt:
                                for k in [5,10,20]:
                                    token=m+('_' if k==10 else f'_{k}_')
                                    assert is_hit[ll[:k]].any()==row[token+'hit'+side]
                        # Resolve ties by decreasing ID and check the three decision boundaries.
                        cut=ties['ECFP4_clear'][i,j]
                        revbase=ties['ECFP4_reverse'][i,j].astype(int)
                        revlead=set(revbase[:8]);fixed=set(order[:8])
                        for m,ll in opts.items():
                            other=(m==alt)
                            srcname='ECFP4' if other else m
                            sideindex=1-j if other else j
                            gaps=ties[srcname+'_clear'][i,sideindex]
                            backwards=ties[srcname+'_reverse'][i,sideindex].astype(int)
                            neworder=revbase[:8].tolist()+[k1 for k1 in backwards if k1 not in revlead][:2]
                            assert len(set(neworder))==10 and eligible[neworder].all()
                            positions=[rank for rank,k1 in enumerate(ll) if k1 not in fixed][:3]
                            exact_edge=int(gaps[positions[1]:positions[2]].any())
                            valid_edge=int(cut[7] and cut[9] and exact_edge)
                            rr=int(is_hit[revbase].any());hh=int(is_hit[neworder].any())
                            if valid_edge:
                                assert set(revbase)==set(order[:10])
                                assert set(neworder)==fixed.union(ll[positions[:2]])
                            edges.append(dict(qid=i,side=side,method=m,base8_clear=cut[7],base10_clear=cut[9],supplement_clear=exact_edge,clear=valid_edge,reverse_base=rr,reverse_hit=hh,reverse_selected=ids(index,neworder)))
                        ref=set(order[:10][is_hit[order[:10]]])
                        for m,ll in opts.items():
                            new=set(ll[:10][is_hit[ll[:10]]])
                            total.append(dict(**info,side=side,model=m,n_ref=len(ref),n_selected=len(new),kept=len(new&ref),new=len(new-ref),dropped=len(ref-new),gain=int(not ref and bool(new)),loss=int(bool(ref) and not new),ref_ids=ids(index,sorted(ref)),selected_ids=ids(index,sorted(new))))
                        for k in (5,10,20):
                            take=k//5;keep=k-take
                            prefix=order[:keep];lead=set(prefix)
                            rem=eligible.copy();rem[prefix]=False
                            left=np.flatnonzero(rem)
                            early=int(is_hit[prefix].any());base=int(is_hit[order[:k]].any())
                            rand=1. if early else 1.-fail(len(left),int(is_hit[left].sum()),take)
                            bins=groups(scores,left,is_hit,20)
                            if k==10:
                                finer=groups(scores,left,is_hit,50)
                                exact=groups(scores,left,is_hit,None)
                            for m,ll in opts.items():
                                pick=[t for t in ll if t not in lead][:take]
                                assert len(pick)==take and rem[pick].all()
                                out=int(early or is_hit[pick].any())
                                if m=='ECFP4':assert pick==order[keep:k].tolist() and out==base
                                prob,avg,free=match(bins,pick,is_hit,early)
                                fine=exactp=exclude=np.nan
                                if k==10:
                                    fine=match(finer,pick,is_hit,early)[0]
                                    exactp=match(exact,pick,is_hit,early)[0]
                                    exclude=match(bins,pick,is_hit,early,True)[0]
                                    assert free==np.isfinite(exclude)
                                assert not (prob==1 and out==0 or prob==0 and out==1)
                                hybrid.append(dict(**info,side=side,k=k,method=m,prefix_hit=early,base=base,hit=out,gain=int(out>base),loss=int(out<base),random=rand,matched=prob,finer=fine,exact=exactp,exclude=exclude,free=int(free),mean_score=scores[pick].mean(),match_mean_score=avg,selected=ids(index,pick),tanimoto='|'.join(f'{scores[t]:.12f}' for t in pick)))
            print(co,len(sub),len(hybrid),flush=True)
    save(pd.DataFrame(edges),a.out/'edges.csv.gz')
    save(pd.DataFrame(structs),a.out/'chemistry.csv.gz')
    save(pd.DataFrame(total),a.out/'replacement.csv.gz')
    save(pd.DataFrame(hybrid),a.out/'lists.csv.gz')
    print(pd.crosstab(pd.DataFrame(structs).chemistry,pd.DataFrame(structs).series))
if __name__=='__main__':main()
