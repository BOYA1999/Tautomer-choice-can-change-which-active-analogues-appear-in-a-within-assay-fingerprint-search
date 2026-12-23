"""Model-free audit of ordered lists against measurements in companion Additional file 2."""
import argparse,gzip,io,os,hashlib,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(os.environ.get("R5_ROOT", Path(__file__).resolve().parents[1]))
r=base/'run'
def verify():
    f=argparse.ArgumentParser()
    f.add_argument('archive',type=Path,nargs='?',default=base.parent/'Additional_file_2.zip')
    source=f.parse_args().archive
    cov=pd.read_csv(r/'coverage.csv')
    q=pd.read_csv(r/'queries.csv.gz')
    z=dict(np.load(r/'top10.npz',allow_pickle=False))
    models=list(z)
    assert models[:5]==['ECFP4','ECFP6','MACCS','ChemBERTa','MoLFormer']
    assert len(q) and len(cov) and not cov.duplicated(['series','assay']).any()
    assert not q.duplicated(['series','assay','compound']).any()
    assert (q.unique==q[[m+'_u' for m in models[:5]]].min(axis=1)).all()
    assert (q.clear==q[[m+'_clear' for m in models[:5]]].min(axis=1)).all()
    assert all(z[m].shape==(len(q),2,10) for m in models)
    assert all(np.array_equal(z[m][q['diff']==0,0],z[m][q['diff']==0,1]) for m in models)
    assert np.array_equal(z['ChemBERTa'][q.chem_collision==1,0],z['ChemBERTa'][q.chem_collision==1,1])
    def read(archive,name):
        buf=archive.read(name)
        if name.endswith('.gz'):buf=gzip.decompress(buf)
        return pd.read_csv(io.BytesIO(buf),low_memory=False)
    visits=0
    with zipfile.ZipFile(source) as archive:
        for ser,table in [('initial','results/structures.csv'),('additional','results/repeat/structures.csv'),('patent','external/evidence/patent_structures.csv.gz')]:
            db=read(archive,table)
            if 'reason' in db:db=db.loc[db.reason.eq('kept')]
            orig=read(archive,'external/evidence/'+ser+'_rankings.csv.gz').set_index(['assay','query'])
            for a,pool in db.groupby('assay'):
                part=q.loc[(q.series==ser)&(q.assay==a)]
                ctl=cov[(cov.series==ser)&(cov.assay==a)].iloc[0]
                assert len(pool)==ctl.records and len(part)==(1-ctl.omit)*int((pool.nM<=1000).sum())
                if part.empty:continue
                pool=pool.sort_values('compound',key=lambda s:s.str.extract(r'(\d+)$')[0].astype(int))
                ids=pool.compound.to_numpy();v=pool.nM.to_numpy()
                pos=np.where(v<=1000)[0]
                assert np.array_equal(ids[pos],part.compound)
                assert np.array_equal(v[pos],part.nM)
                old=orig.loc[[(a,s) for s in ids[pos]]]
                ok=np.ones((len(pos),len(v)),bool)
                for col in ['source_block','achiral']:
                    arr=pool[col].to_numpy(); ok&=arr[pos,None]!=arr[None,:]
                win=(10*v[None,:]<=v[pos,None]+1e-10)
                assert np.array_equal(ok.sum(1),part.candidates)
                assert np.array_equal((win&ok).sum(1),part.opportunities)
                assert np.array_equal((win&ok).any(1),part.available)
                for model in models:
                    lists=z[model][part.index]
                    assert (lists<len(v)).all() and ok[np.arange(len(part))[:,None,None],lists].all()
                    assert (np.diff(np.sort(lists.astype(int),axis=2),axis=2)>0).all()
                    for j,lab in enumerate('PC'):
                        ll=lists[:,j]
                        assert np.array_equal(win[np.arange(len(part))[:,None],ll].any(1),part[model+'_hit'+lab])
                        assert np.allclose(v[ll].min(1),part[model+'_'+lab+'value'],rtol=1e-13,atol=1e-13)
                        if model=='ECFP4':
                            assert np.array_equal(ids[ll],np.array([s.split('|')[:10] for s in old[lab+'_ids']]))
                    active=np.sort(np.where(v[lists]<=1000,lists,len(v)),axis=2)
                    assert np.array_equal((active[:,0]!=active[:,1]).any(1),part[model+'_changed'])
                    assert np.array_equal((active[:,0]<len(v)).sum(1)!=(active[:,1]<len(v)).sum(1),part[model+'_count'])
                    assert np.array_equal([len(set(x)-set(y)) for x,y in lists],part[model+'_repl'])
                visits+=len(part)
            print(ser,'verified',flush=True)
    assert visits==len(q)
    print('Verified',visits,'paired queries and',2*len(z)*visits,'ordered lists against the source panels.')
if __name__=='__main__':verify()
