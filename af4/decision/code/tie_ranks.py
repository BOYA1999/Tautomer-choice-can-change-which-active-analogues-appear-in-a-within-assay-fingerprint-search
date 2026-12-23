"""Recompute tied boundaries and reverse-ID rankings using the main frozen-model replay cache."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2')
import numpy as np,pandas as pd
from pathlib import Path
from rdkit import DataStructs
from threadpoolctl import threadpool_limits
import argparse
import os
here=Path(os.environ['R5_ROOT'])/'decision'
def run(cache,source,create):
    d=pd.read_csv(cache/'mapped.csv',low_memory=False)
    d=d[d.omit.eq(0)]
    q=pd.read_csv(source/'queries.csv.gz')
    q=q[q['diff'].eq(1)&q.available.eq(1)].reset_index(drop=True)
    assert len(q)>0 and not q.duplicated(['assay','compound']).any()
    ranked=dict(np.load(here/'inputs/top20_eligible.npz'))
    data={}
    for name,rank in ranked.items():
        a=np.load(cache/(name+'.npy'),mmap_mode='r')
        rev=np.full((len(q),2,10),65535,dtype='uint16')
        clear=np.zeros((len(q),2,19),dtype='uint8')
        for (co,aid),sq in q.groupby(['series','assay'],sort=False):
            g=d[d.assay.eq(aid)&d.series.eq(co)]
            assert (np.diff(g.cid.to_numpy())>0).all()
            ids=g.compound.to_numpy()
            cc=g.ci.to_numpy();pp=g.pi.to_numpy()
            key=g.source_block.to_numpy();ach=g.achiral.to_numpy()
            pos=pd.Index(ids).get_indexer(sq.compound)
            assert (pos>=0).all()
            if name in ['ChemBERTa','MoLFormer']:
                def unit(idx):
                    w=a[idx].astype('float64')
                    return w/np.linalg.norm(w,axis=1)[:,None]
                lib=unit(cc)
                value=[np.round(unit(indices[pos])@lib.T,12) for indices in (pp,cc)]
            else:
                lib=[DataStructs.CreateFromBinaryText(a[k].tobytes()) for k in cc]
                def val(ix):
                    b=DataStructs.CreateFromBinaryText(a[ix].tobytes())
                    return np.asarray(DataStructs.BulkTanimotoSimilarity(b,lib))
                value=[np.asarray([val(k) for k in indices[pos]]) for indices in (pp,cc)]
            for i,x,idx in zip(range(len(pos)),pos,sq.index):
                valid=np.flatnonzero((key!=key[x])&(ach!=ach[x]))
                for j in range(2):
                    f=value[j][i]
                    order=valid[np.argsort(-f[valid],kind='stable')[:20]]
                    assert np.array_equal(order,rank[idx,j]),(name,idx,j)
                    clear[idx,j]=(f[order][:-1]>f[order][1:])
                    rev[idx,j]=valid[::-1][np.argsort(-f[valid[::-1]],kind='stable')[:10]]
        assert not (rev==65535).any()
        assert np.array_equal(clear[:,:,9].min(1),q[name+'_clear'].values)
        data[name+'_reverse']=rev;data[name+'_clear']=clear
        print(name,'ordered rankings agree and strict boundaries verified',flush=True)
    dest=here/'inputs/ties.npz'
    if create:
        assert not dest.exists()
        np.savez_compressed(dest,**data)
    archived=dict(np.load(dest))
    for k,v in data.items():assert np.array_equal(archived[k],v),k
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',type=Path,required=True);ap.add_argument('--input',type=Path,default=here.parent/'run')
    ap.add_argument('--export',action='store_true',help=argparse.SUPPRESS)
    args=ap.parse_args()
    with threadpool_limits(limits=2):run(args.cache,args.input,args.export)
