"""Descriptive post hoc panel composition check for the aromatic N to N category."""
from pathlib import Path
import sys,pandas as pd,numpy as np
def main(path):
    t=pd.read_csv(path/'chemistry.csv.gz')
    t['aromatic']=t.chemistry.eq('aromatic_N-N').astype(int)
    t['switch']=(t.ecfp4_parent!=t.ecfp4_canonical).astype(int)
    rows=[];details=[]
    for co,d in t.groupby('series'):
        for sc,z in [('all',d),('first',d[d['first']==1])]:
            tmp=z.groupby('assay').aromatic.nunique()
            both=z[z.assay.isin(tmp[tmp==2].index)]
            for period,v in [('any_panel',z),('mixed_panels',both)]:
                for label,h in [('aromatic_N-N',v[v.aromatic==1]),('other',v[v.aromatic==0])]:
                    rows.append(dict(series=co,scope=sc,comparison=period,category=label,
                        n=len(h),switch=h.switch.sum(),panels=h.assay.nunique(),panels_with_event=h[h.switch==1].assay.nunique(),
                        ever_collide=h.collision.sum(),switch_and_collide=h[h.collision==1].switch.sum(),
                        equal_panel_percent=100*h.groupby('assay').switch.mean().mean()))
            for aid,w in both.groupby('assay'):
                u=w[w.aromatic==1];v=w[w.aromatic==0]
                details.append(dict(series=co,scope=sc,assay=aid,n_NN=len(u),switch_NN=u.switch.sum(),n_other=len(v),switch_other=v.switch.sum(),difference_pp=100*(u.switch.mean()-v.switch.mean())))
    for f,data in [('overlap',rows),('mixed_panels',details)]:
        pd.DataFrame(data).to_csv(path/(f+'.csv'),index=False,float_format='%.10g',lineterminator='\n')
if __name__=='__main__':main(Path(sys.argv[1]))
