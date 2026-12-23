"""Compare representations with a fixed within-panel candidate pool and deterministic ID ties."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2')
from prepare import *
from rdkit import DataStructs
from threadpoolctl import threadpool_limits
from scipy.stats import hypergeom

def eligibility():
    x=pd.read_csv(cache/'records.csv')
    tq=pd.read_csv(cache/'token_quality.csv')
    x['query']=x.nM.le(1000)
    pi=x.pi.to_numpy();ci=x.ci.to_numpy()
    x['unsupported']=((tq.ok.to_numpy()[ci]==0)|((tq.ok.to_numpy()[pi]==0)&x['query'])).astype(int)
    for key in ['chem_loss','mol_loss','atom_unknown']:
        h=tq[key].to_numpy()
        x[key]=h[ci]|(x['query'].to_numpy()&h[pi])
    for k in ['chem','mol','atom']:
        h=tq[k+'_id'].to_numpy()
        x[k+'_collision']=((h[ci]==h[pi])&(x['diff'].eq(1))&x['query']).astype(int)
    x['omit']=x.groupby(['series','assay']).unsupported.transform('max')
    x['chem_panel_loss']=x.groupby(['series','assay']).chem_loss.transform('max')
    tab=x.groupby(['series','assay'],sort=False).agg(records=('compound','size'),queries=('query','sum'),long_records=('unsupported','sum'),omit=('omit','max'),chem_loss=('chem_loss','sum'),mol_loss=('mol_loss','sum'),atom_unknown=('atom_unknown','sum')).reset_index()
    csv(tab,out/'coverage.csv')
    print(tab.groupby('series').sum(numeric_only=True).to_string(),flush=True)
    x.to_csv(cache/'mapped.csv',index=False,lineterminator='\n')
    return x

def compare(model,df):
    f=np.load(cache/(model+'.npy'),mmap_mode='r')
    binary=model in fpnames
    if binary:
        fp=[DataStructs.CreateFromBinaryText(row.tobytes()) for row in f]
    y=df if model=='ECFP4' else df.query("omit==0")
    n=int(y['query'].sum())
    # Indices of the first 20 neighbours by numeric ID order within the panel.
    tops=np.full((n,2,20),65535,dtype='uint16')
    diag=np.zeros((n,5),dtype='uint8')
    pos=0
    for (_,aid),g in y.groupby(['series','assay'],sort=False):
        ci=g.ci.to_numpy();pi=g.pi.to_numpy()
        q=np.flatnonzero(g['query'].to_numpy())
        assert (np.diff(g.cid.to_numpy())>0).all() and len(g)<65535
        ach=g.achiral.to_numpy();key=g.source_block.to_numpy()
        if binary:
            lib=[fp[j] for j in ci]
            vals=lambda j: np.array(DataStructs.BulkTanimotoSimilarity(fp[j],lib))
            cd=np.array([vals(ci[i]) for i in q]);pdif=np.array([vals(pi[i]) if pi[i]!=ci[i] else cd[k] for k,i in enumerate(q)])
        else:
            def unit(z):
                a=f[z].astype('float64');den=np.linalg.norm(a,axis=1)
                assert (den>0).all()
                return a/den[:,None]
            lib=unit(ci)
            cd=np.round(lib[q]@lib.T,12)
            pdif=cd.copy()
            mask=pi[q]!=ci[q]
            if mask.any():pdif[mask]=np.round(unit(pi[q[mask]])@lib.T,12)
        for z,i in enumerate(q):
            cand=np.flatnonzero((ach!=ach[i])&(key!=key[i]))
            assert len(cand)>=11
            for j,scores in enumerate([pdif[z],cd[z]]):
                diag[pos,j]=np.count_nonzero(scores>=scores[i])==1
                best=cand[np.argsort(-scores[cand],kind='stable')[:20]]
                tops[pos,j,:len(best)]=best
                diag[pos,j+2]=scores[best[9]]>scores[best[10]]
            diag[pos,4]=int(not np.array_equal(f[pi[i]],f[ci[i]]))
            pos+=1
    assert pos==n
    qdata=y[y['query']].copy()
    if model=='ECFP4':
        old=pd.concat(pd.read_csv(root/'external/evidence'/(c+'_rankings.csv.gz')) for c in series).set_index(['assay','query'])
        ordered=old.loc[pd.MultiIndex.from_frame(qdata[['assay','compound']])]
        assert (ordered.unique_first.to_numpy()==diag[:,:2].min(1)).all()
        assert (ordered.clear10.to_numpy()==diag[:,2:4].min(1)).all()
        assert (ordered.fp_changed.to_numpy()==diag[:,4]).all()
        for j,typ in enumerate('PC'):
            ids=[]
            for _,g in y.groupby('assay',sort=False):
                sl=tops[len(ids):len(ids)+int(g['query'].sum()),j,:10]
                ids.extend('|'.join(r) for r in g.compound.to_numpy()[sl])
            assert (ordered[typ+'_ids'].str.split('|').map(lambda r:'|'.join(r[:10])).to_numpy()==np.array(ids)).all()
        print('Both ordered top tens reproduced for',len(qdata),'R4 queries.',flush=True)
        keep=qdata.omit.eq(0).to_numpy()
        tops=tops[keep];diag=diag[keep]
    np.savez_compressed(cache/(model+'_ranks.npz'),top=tops,checks=diag)
    print('ranked',model,len(tops),'unique first',diag[:,:2].min(1).sum(),'different vectors',diag[:,4].sum(),flush=True)
def run():
    df=eligibility()
    with threadpool_limits(limits=2):
        for key in (sys.argv[1:] or main+extra):compare(key,df)
if __name__=='__main__':run()
