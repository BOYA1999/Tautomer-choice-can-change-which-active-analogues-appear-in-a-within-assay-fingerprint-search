"""Derive all endpoints independently of the model loaders, from within-panel list positions."""
from prepare import *
from scipy.stats import hypergeom
methods=main+extra
def compute():
    df=pd.read_csv(cache/'mapped.csv')
    data=df[df.omit==0].copy()
    q=data[data['query']].copy().reset_index(drop=True)
    frames=[]
    for _,g in data.groupby(['series','assay'],sort=False):
        ids=g.index.to_numpy();ki=g.source_block.to_numpy();ach=g.achiral.to_numpy()
        nm=g.nM.to_numpy()
        for i in np.flatnonzero(g['query'].to_numpy()):
            eligible=(ki!=ki[i])&(ach!=ach[i])
            frames.append([ids[0],len(ids),int(eligible.sum()),int((eligible & (10*nm<=nm[i]+1e-10)).sum())])
    q[['offset','n_panel','candidates','opportunities']]=frames
    q['available']=(q.opportunities>0).astype('int8')
    q['random_miss']=hypergeom.pmf(0,q.candidates,q.opportunities,10)
    q['base']=1
    q['unique']=1
    q['clear']=1
    q['three_unique']=1
    nm=df.nM.to_numpy(); records=df.compound.to_numpy()
    qn=q.nM.to_numpy()
    offsets=q.offset.to_numpy()[:,None,None]
    ids={}
    derived={}
    for model in methods:
        r=np.load(cache/(model+'_ranks.npz'))
        top,diag=r['top'],r['checks']
        assert len(top)==len(q) and (top[:,:,:10]!=65535).all()
        unique=diag[:,:2].min(1);clear=diag[:,2:4].min(1)
        if model in main:
            q['unique']*=unique;q['clear']*=clear
        if model in ['ECFP4','ChemBERTa','MoLFormer']:q['three_unique']*=unique
        derived[model+'_u']=unique;derived[model+'_clear']=clear;derived[model+'_diff']=diag[:,4]
        assert not diag[q['diff']==0,4].any()
        ordered=top.astype(int)+offsets
        ordered[top==65535]=0
        for k in [5,10,20]:
            assert (top[:,:,:k]==65535).any(axis=(1,2)).sum()==(q.candidates<k).sum()
            idx=ordered[:,:,:k]
            f=nm[idx]
            a,b=idx[:,0],idx[:,1]
            both=(a[:,:,None]==b[:,None,:])
            pa,ca=f[:,0,:]<=1000,f[:,1,:]<=1000
            act=(((~both.any(2)) & pa).any(1)|((~both.any(1))&ca).any(1)).astype('int8')
            h=(10*f<=qn[:,None,None]+1.e-10).any(2).astype('int8')
            key=model+('_' if k==10 else '_'+str(k)+'_')
            derived[key+'changed']=act
            derived[key+'hitP']=h[:,0]
            derived[key+'hitC']=h[:,1]
            if k==10:
                ids[model]=top[:,:,:10]
                derived[key+'repl']=(k-both.any(2).sum(1)).astype('int8')
                derived[key+'count']=(pa.sum(1)!=ca.sum(1)).astype('int8')
                derived[key+'Pvalue']=f[:,0].min(1)
                derived[key+'Cvalue']=f[:,1].min(1)
                assert (act[diag[:,4]==0]==0).all()
                assert (derived[key+'repl'][diag[:,4]==0]==0).all()
                assert not h[q.available==0].any()
                assert (np.abs(h[:,0]-h[:,1])<=act).all()
                if model=='ECFP4':
                    old=pd.concat(pd.read_csv(root/'external/evidence'/(co+'_rankings.csv.gz')) for co in series).set_index(['assay','query'])
                    old=old.loc[pd.MultiIndex.from_frame(q[['assay','compound']])]
                    for a1,b1 in [('available',q.available),('active_change',act),('better_P',h[:,0]),('better_C',h[:,1]),('extra',derived[key+'repl'])]:
                        assert (old[a1].to_numpy()==np.asarray(b1)).all(),a1
    keep=['series','assay','set','compound','nM','same_key','new_target','conservative','diff','chem_loss','mol_loss','atom_unknown','chem_collision','mol_collision','atom_collision','chem_panel_loss','n_panel','candidates','opportunities','available','random_miss','unique','clear','three_unique']
    q=pd.concat([q[keep],pd.DataFrame(derived)],axis=1)
    q.to_csv(out/'queries.csv.gz',index=False,lineterminator='\n',compression={'method':'gzip','mtime':0})
    np.savez_compressed(out/'top10.npz',**ids)
    print(q.groupby('series')[['diff','available','unique','chem_collision','mol_collision','chem_loss','mol_loss','atom_unknown']].sum().to_string())
    print(q[q['diff']==1].groupby('series')[['available','unique','same_key','chem_collision','chem_loss']].sum().to_string())
    for label,ss in [('all',q),('diff',q[q['diff']==1]),('unique',q[q.unique==1]),('unique_diff',q[(q.unique*q['diff'])==1])]:
        a=ss[ss.series=='patent'];b=a[a.available.eq(1)]
        print(label,'patents',len(a),len(b),a.assay.nunique(),b.assay.nunique())
        for m in methods:
            p=b[m+'_hitP'];c=b[m+'_hitC']
            print(m,int(a[m+'_changed'].sum()),round(100*a[m+'_changed'].mean(),2),round(a[m+'_repl'].mean(),2),int((p!=c).sum()),int(((p+c)==0).sum()),round(100*(1-(p+c).mean()/2),2))
if __name__=='__main__': compute()
