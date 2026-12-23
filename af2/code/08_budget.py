"""Exploratory separation of candidate availability from ranking at equal list lengths."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
def summarize(y):
    h=y.groupby(['set','assay']).agg(n=('m','size'),d=('d','sum'))
    rng=np.random.default_rng(20261213)
    boot=np.zeros((10000,2))
    for _,a in h.groupby(level=0):
        n=len(a);boot+=rng.multinomial(n,np.ones(n)/n,size=10000)@a.values
    lo,hi=np.quantile(boot[:,1]/boot[:,0],[.025,.975])
    return dict(n=len(y),panels=len(h),m=int(y.m.sum()),u=int(y.u.sum()),only_m=int((y.d>0).sum()),only_u=int((y.d<0).sum()),
        mean_delta=y.d.mean(),lo=lo,hi=hi,macro=(h.d/h.n).mean(),positive=int((h.d>0).sum()),negative=int((h.d<0).sum()))
def main():
    ids=['assay','query','index']
    a=pd.read_csv(R/'retrieval.csv.gz').merge(pd.read_csv(R/'rank_check.csv.gz'),on=ids,validate='one_to_one')
    a=a[a.both_unique & a.self_sim.ge(.5)]
    a=a[a.groupby(['assay','query']).assay.transform('size').eq(2)].copy()
    assert a.groupby(['assay','query']).size().eq(2).all()
    out=[];paired=[]
    for index,d in a.groupby('index'):
        m,u=('C','P') if index=='canonical' else ('P','C')
        sub=d[['assay','query','set','index','same_key','clear10','available_10x','self_sim']].copy()
        for tag,which in [('m',m),('u',u)]:
            rank=d['nearest_10x_'+which]
            sub[tag+'_n']=d['sim50_'+which.lower()+'_size']
            sub[tag+'_rank']=rank
            sub['unfiltered_'+tag]=((rank>0)&(rank<=10)).astype(int)
            sub['cutoff_'+tag]=((rank>0)&(rank<=sub[tag+'_n'])).astype(int)
            assert sub['cutoff_'+tag].eq(d['sim50_better_'+which]).all()
        sub['size']=sub[['m_n','u_n']].min(axis=1)
        for tag in ['m','u']:
            rank=sub[tag+'_rank']
            sub['equal_'+tag]=((rank>0)&(rank<=sub['size'])).astype(int)
        paired.append(sub)
        for scope,frame in [('overall',sub),('same_key',sub[sub.same_key]),('both_have_ten',sub[sub['size'].eq(10)]),
                ('both_nonempty',sub[sub['size'].gt(0)]),('without_CLK2',sub[sub.assay.ne('CHEMBL5363955')]),
                ('clear_cutoffs',sub[sub.clear10]),('opportunity',sub[sub.available_10x.gt(0)])]:
            for group in ['pooled']+sorted(frame.set.unique().tolist()):
                y=frame.copy() if group=='pooled' else frame[frame.set==group].copy()
                for comparison in ['unfiltered','cutoff','equal']:
                    y['m']=y[comparison+'_m'];y['u']=y[comparison+'_u'];y['d']=y.m-y.u
                    out.append(dict(index=index,scope=scope,set=group,comparison=comparison,**summarize(y)))
    df=pd.DataFrame(out)
    df.to_csv(R/'budget_summary.csv',index=False)
    record=pd.concat(paired,ignore_index=True)
    record.to_csv(R/'budget_pairs.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(df[(df.scope=='overall') & (df['set']=='pooled')].round(5).to_string(index=False))
    for ind,s in record.groupby('index'):
        h=s[s.cutoff_m>s.cutoff_u]
        print(ind,'matched only:',len(h),'unmatched empty:',sum(h.u_n==0),'matched rank past unmatched length:',sum(h.m_rank>h.u_n))
if __name__=='__main__':main()
