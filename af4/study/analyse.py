"""Query-weighted, paired analyses. Reads only the archived query endpoints."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2')
from prepare import *
from threadpoolctl import threadpool_limits
methods=main+extra
def definitions(d):
    U=d.unique.eq(1);D=d['diff'].eq(1);X=d.chem_collision.eq(1)
    good=d.mol_loss.eq(0)&d.atom_unknown.eq(0)
    keep=d.same_key.eq(1)
    return {'full':D|~D,'common':U,'distinct':D,'both':D&U,
        'collapse':X,'separate':D&~X,'common_collapse':X&U,'common_separate':D&~X&U,
        'ECFP4_first':D&d.ECFP4_u.eq(1),'three':D&d.three_unique.eq(1),'full_key':D&keep,
        'full_key_common':D&keep&U,'strict':D&keep&U&d.clear.eq(1),
        'lossless_pair':D&d.chem_loss.eq(0)&good,'lossless_mol_atom':good&D,
        'unchanged':~D,'new_targets':D&d.new_target.eq(1),'conservative':D&d.conservative.eq(1)}
def aggregate(s,maskname,co,k,endpoint):
    if s.empty:return []
    pfx='_' if k==10 else '_'+str(k)+'_'
    pp=np.column_stack([s[m+pfx+'hitP'].values for m in methods]).astype(float)
    cc=np.column_stack([s[m+pfx+'hitC'].values for m in methods]).astype(float)
    Y={'identity':np.column_stack([s[m+pfx+'changed'] for m in methods])} if endpoint=='id' else {'miss':1-(pp+cc)/2,'neither':((pp+cc)==0).astype(int),'switch':np.abs(pp-cc),'parent_miss':1-pp,'canonical_miss':1-cc}
    if endpoint=='id' and k==10:
        Y.update(replacements=np.column_stack([s[m+'_repl'] for m in methods]))
    wide=np.column_stack([np.ones(len(s)),*Y.values()]).astype(float)
    mat=pd.DataFrame(wide).groupby([s.set.to_numpy(),s.assay.to_numpy()],sort=True).sum()
    npanels=len(mat)
    rng=np.random.default_rng(20261214)
    tot=wide.sum(0)
    agg=tot[1:]/tot[0]
    draw=np.zeros((10000,wide.shape[1]))
    for _,g in mat.groupby(level=0,sort=True):
        n=len(g)
        draw+=rng.multinomial(n,np.full(n,1/n),size=10000).astype(float)@g.to_numpy()
    db=draw[:,1:]/draw[:,[0]]
    loo=tot-mat.to_numpy()
    loo=loo[:,1:]/loo[:,[0]] if npanels>1 else agg[None,:]
    means=mat.to_numpy()[:,1:]/mat.to_numpy()[:,[0]]
    rec=[]
    for ii,(metric,value) in enumerate(Y.items()):
        col=ii*len(methods)
        unit=1 if metric=='replacements' else 100
        for j,m in enumerate(methods):
            jj=col+j
            row=dict(series=co,scope=maskname,k=k,metric=metric,model=m,queries=len(s),panels=npanels,total=value[:,j].sum(),estimate=unit*agg[jj],equal_panel_mean=unit*means[:,jj].mean(),delta=unit*(agg[jj]-agg[col]),lower_count=int((value[:,j]<value[:,0]).sum()),higher_count=int((value[:,j]>value[:,0]).sum()),equal_count=int((value[:,j]==value[:,0]).sum()))
            if npanels>1:
                v=unit*(loo[:,jj]-loo[:,col])
                row.update(loo_min=v.min(),loo_max=v.max())
                row['lo'],row['hi']=unit*np.quantile(db[:,jj],[.025,.975])
                row['delta_lo'],row['delta_hi']=unit*np.quantile(db[:,jj]-db[:,col],[.025,.975])
            rec.append(row)
    return rec
def run():
    q=pd.read_csv(out/'queries.csv.gz')
    stats=[];cov=[]; counts=[]
    for co in series:
        d=q[q.series==co]
        for m in methods:
            cov.append(dict(series=co,model=m,queries=len(d),panels=d.assay.nunique(),self_both=int(d[m+'_u'].sum()),distinct=int(d['diff'].sum()),self_both_distinct=int(d.loc[d['diff']==1,m+'_u'].sum()),vector_diff=int(d[m+'_diff'].sum()),any_tenth_tie=int((d[m+'_clear']==0).sum())))
        for label,mask in definitions(d).items():
            s=d.loc[mask]
            if s.empty:continue
            counts.append(dict(series=co,scope=label,n=len(s),panels=s.assay.nunique(),with_improvement=s.available.sum(),panels_with_improvement=s.loc[s.available==1,'assay'].nunique(),chem_collisions=s.chem_collision.sum(),chem_diff_tokens_with_missing_chars=s.loc[s.chem_collision==0,'chem_loss'].sum(),mol_loss=s.mol_loss.sum(),chem_atom_unknown=s.atom_unknown.sum(),unique=s.unique.sum(),random_miss=100*s.loc[s.available.eq(1),'random_miss'].mean()))
            if s.assay.nunique()<2:continue
            for k in ([5,10,20] if label in ['common','distinct','both'] else [10]):
                eligible=s[s.candidates>=k]
                stats.extend(aggregate(eligible,label,co,k,'id'))
                stats.extend(aggregate(eligible[eligible.available==1],label,co,k,'opportunity'))
        print('analysed',co,flush=True)
    csv(pd.DataFrame(cov),out/'first_place.csv')
    csv(pd.DataFrame(counts),out/'cohorts.csv')
    a=pd.DataFrame(stats);csv(a,out/'contrasts.csv')
    print(a.query('series=="patent" and scope in ["common","distinct","both"] and k==10 and metric in ["identity","miss"] and model in ["ECFP4","ChemBERTa","MoLFormer","ChemAtom"]').loc[:,['scope','metric','model','queries','panels','estimate','delta','delta_lo','delta_hi','loo_min','loo_max']].round(3).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
