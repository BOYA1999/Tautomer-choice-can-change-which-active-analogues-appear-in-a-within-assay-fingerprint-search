"""Post hoc checks of boundary ties, registration identity and potency opportunity."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]/'results'
def main():
    out=[]
    for lab,folder in [('initial',R),('repeat',R/'repeat')]:
        t=pd.read_csv(folder/'retrieval.csv.gz').query("index=='canonical' & both_unique").copy()
        t['switch']=t.top10_better_P.ne(t.top10_better_C)
        t['gain']=t.top10_better_C.gt(t.top10_better_P)
        t['loss']=t.top10_better_C.lt(t.top10_better_P)
        for name,df in [('all',t),('clear10',t[t.clear10]),('same_key',t[t.same_key]),('clear10_same_key',t[t.clear10 & t.same_key]),('opportunity',t[t.available_10x>0]),('without_CLK2',t[t.assay!='CHEMBL5363955'])]:
            out.append(dict(cohort=lab,comparison='top10',scope=name,n=len(df),panels=df.assay.nunique(),
                panels_changed=df.loc[df.top10_active_changed>0,'assay'].nunique(),
                active_changed=df.top10_active_changed.sum(),active_rate=df.top10_active_changed.mean(),
                equal_panel_active_rate=df.groupby('assay').top10_active_changed.mean().mean(),
                changed_10x=df.switch.sum(),C_only=df.gain.sum(),P_only=df.loss.sum(),
                diff_pp=100*(df.gain.mean()-df.loss.mean())))
        b=pd.read_csv(folder/'budget_pairs.csv.gz').query("index=='canonical'").merge(t[['assay','query','C_T','P_T']],on=['assay','query'],validate='one_to_one')
        def free(row):
            k=row.size_equal
            if k==0:return True
            if k==10:return row.clear10
            return all(float(v.split('|')[k-1])>float(v.split('|')[k]) for v in (row.C_T,row.P_T))
        b=b.rename(columns={'size':'size_equal'})
        b['tie_free_min']=[free(x) for x in b.itertuples()]
        clear=b['tie_free_min'] & b.clear10
        for name,df in [('all',b),('clear_both_boundaries',b[clear]),('same_key_clear',b[clear & b.same_key]),('same_key_clear_opportunity',b[clear&b.same_key&(b.available_10x>0)])]:
            for label in ['unfiltered','cutoff','equal']:
                m=df[label+'_m'];u=df[label+'_u']
                out.append(dict(cohort=lab,comparison=label,scope=name,n=len(df),panels=df.assay.nunique(),
                    changed_10x=(m!=u).sum(),C_only=(m>u).sum(),P_only=(m<u).sum(),
                    diff_pp=100*(m-u).mean(),C_hits=m.sum(),P_hits=u.sum()))
    q=pd.DataFrame(out)
    q.to_csv(R/'boundary_sensitivity.csv',index=False)
    print(q.round(5).to_string(index=False))
if __name__=='__main__':main()