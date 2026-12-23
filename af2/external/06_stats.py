"""Assay-level paired resampling and prespecified/sensitivity contrasts."""
from pathlib import Path
import pandas as pd,numpy as np,sys
B=Path(__file__).resolve().parent
E=B/'evidence'
rows=[];details=[]
def analyse(d,co,sub,kind):
 vals={}
 if kind=='top10':
  vals={k:(d[k],d[k]*0) for k in ['any_change','active_change','active_number','switch','fp_changed']}
  vals['identity_only']=(d.active_change-d.active_number,d.active_change*0)
  vals['tenfold']=(d.better_C,d.better_P)
  vals['U_extendC']=(d.U,d.extend_C)
  vals['U_extendP']=(d.U,d.extend_P)
  vals['U_baseC']=(d.U,d.better_C)
  vals['U_baseP']=(d.U,d.better_P)
 else:
  for i in ['C','P']:
   for cond in ['fixed','filter','equal']:
    vals[i+'_'+cond]=(d[i+'_'+cond+'_matched'],d[i+'_'+cond+'_other'])
   vals[i+'_reduction']=(d[i+'_filter_matched']-d[i+'_equal_matched'],d[i+'_filter_other']-d[i+'_equal_other'])
 d=d.copy();d['n']=1
 for key,(x,y) in vals.items():d[key]=x-y
 t=d.groupby('assay',sort=True)[['n']+list(vals)].sum()
 rng=np.random.default_rng(20261214)
 mats=[]
 for group,z in d.groupby('set'):
  n=z.assay.nunique()
  m=t.loc[sorted(z.assay.unique())].to_numpy()
  mats.append(rng.multinomial(n,np.full(n,1/n),size=10000)@m)
 a=np.sum(mats,axis=0)
 lo,hi=np.quantile(100*a[:,1:]/a[:,[0]], [.025,.975],axis=0)
 for j,(key,(x,y)) in enumerate(vals.items()):
  v=t[key]
  dif=(x-y).sum()
  rows.append(dict(series=co,subset=sub,condition=kind,metric=key,n=len(d),panels=len(t),left=int(x.sum()),right=int(y.sum()),left_only=int((x>y).sum()),right_only=int((x<y).sum()),net=int(dif),estimate=100*dif/len(d),lo=lo[j],hi=hi[j],positive=int((v>0).sum()),negative=int((v<0).sum()),panel_mean=100*(v/t.n).mean(),loo_min=(100*(dif-v)/(len(d)-t.n)).min(),loo_max=(100*(dif-v)/(len(d)-t.n)).max(),largest_panel=v.abs().idxmax(),largest_count=int(v.at[v.abs().idxmax()]),extra_records=int(d.extra.sum()) if kind=='top10' else None))
 if sub=='all':
  tt=t.reset_index()
  tt['series']=co;tt['condition']=kind
  if kind=='top10':
   for col in ['extra','U','extend_C','extend_P','better_C','better_P']:
    tt[col]=tt.assay.map(d.groupby('assay')[col].sum())
  details.append(tt)
def main():
 for co in ['initial','additional','patent']:
  d=pd.read_csv(E/(co+'_rankings.csv.gz'))
  a=d[d.unique_first.eq(1)];b=d[d.common.eq(1)]
  masks={'all':d.unique_first.ge(0),'same_key_clear10':d.clear10.eq(1)&d.same_key.eq(1),'fp_changed':d.fp_changed.eq(1),'available':d.available.eq(1)}
  if co=='initial':masks['omit_CLK2']=d.assay.ne('CHEMBL5363955')
  if co=='patent':
   masks.update(new_accession=d.new_target.eq(1),conservative=d.conservative.eq(1),new_conservative=d.new_target.eq(1)&d.conservative.eq(1),omit_max=d.assay.ne(a.groupby('assay').active_change.sum().idxmax()))
  for sub,mask in masks.items():
   analyse(d[mask&d.unique_first.eq(1)],co,sub,'top10')
   analyse(d[mask&d.common.eq(1)],co,sub,'common')
  analyse(a[(a.clear10==1)&(a.tie_free_extension==1)],co,'clear_both_lengths','top10')
  analyse(b[(b.same_key==1)&(b.C_equal_clear==1)&(b.clear10==1)],co,'clear_with_equal','common')
 df=pd.DataFrame(rows)
 df.to_csv(E/'paired_results.csv',index=False)
 pd.concat(details).to_csv(E/'per_panel.csv',index=False)
 print(df.query("series=='patent' and subset=='all' or subset=='all' and metric=='U_extendC'")[['series','metric','n','left','right','left_only','right_only','net','estimate','lo','hi','positive','negative']].round(3).to_string(index=False))
 print(df.query("series=='patent' and metric in ['active_change','C_filter','C_equal']")[['subset','metric','n','net','estimate','lo','hi']].round(3).to_string(index=False))
if __name__=='__main__':main()