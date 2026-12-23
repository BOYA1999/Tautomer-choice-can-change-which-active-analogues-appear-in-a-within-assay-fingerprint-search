"""Query-weighted paired retrieval analyses with whole-assay bootstrap."""
from pathlib import Path
import numpy as np,pandas as pd
base=Path(__file__).resolve().parents[1];out=base/'output'
methods='ECFP4 ChemBERTa MoLFormer ECFP6 MACCS ChemAtom ChemMean MolCore TokenCount'.split()
def interval(t,values,prefix):
 g=pd.DataFrame(dict(a=t.assay.values,v=np.asarray(values,dtype=float))).groupby('a').v.agg(['sum','size'])
 y=g['sum'].to_numpy();n=g['size'].to_numpy()
 ans={prefix+'_pct':100*y.sum()/n.sum()}
 if len(g)>1:
  w=np.random.default_rng(20261214).multinomial(len(g),np.ones(len(g))/len(g),10000)
  ci=np.quantile(100*(w@y)/(w@n),[.025,.975]);loo=100*(y.sum()-y)/(n.sum()-n)
  for k,v in zip(['lo','hi','loo_min','loo_max','macro'],[*ci,loo.min(),loo.max(),100*(y/n).mean()]):ans[prefix+'_'+k]=v
 return ans
pop=[];comp=[];pan=[];loo=[]
def add(t,scenario,co,name):
 if not len(t):return
 meta=dict(scenario=scenario,cohort=co,analysis=name,queries=len(t),panels=t.assay.nunique(),opportunities=t.available.sum())
 pop.append(dict(**meta,changed_strings=t['diff'].sum(),fp_changes=t.ECFP4_diff.sum(),active_set_changes=t.ECFP4_changed.sum(),constant_count_changes=(t.ECFP4_changed-t.ECFP4_count).sum(),affected_panels=t[t.ECFP4_changed.eq(1)].assay.nunique(),median_panel_pct=t.groupby('assay').ECFP4_changed.mean().median()*100,any_active_loss=t.ECFP4_lost.gt(0).sum(),any_active_gain=t.ECFP4_gained.gt(0).sum(),lost_links=t.ECFP4_lost.sum(),gained_links=t.ECFP4_gained.sum(),only_parent=t.ECFP4_Ponly.sum(),only_canonical=t.ECFP4_Conly.sum(),switches=t.ECFP4_switch.sum(),switch_panels=t[t.ECFP4_switch.eq(1)].assay.nunique(),switch_same_count=((t.ECFP4_count==0)&(t.ECFP4_switch==1)).sum(),chem_collisions=t.chem_collision.sum(),mol_collisions=t.mol_collision.sum(),atom_collisions=t.atom_collision.sum(),**interval(t,t.ECFP4_changed,'ch'),**interval(t,t.ECFP4_switch,'sw')))
 for m in methods:
  p=t[m+'_hitP'].values;c=t[m+'_hitC'].values;p0=t.ECFP4_hitP.values;c0=t.ECFP4_hitC.values
  a=dict(**meta,method=m,different_active=t[m+'_changed'].sum(),diff_pct=100*t[m+'_changed'].mean(),unique_first=t[m+'_u'].sum(),only_parent=sum(p>c),only_canonical=sum(c>p),both_hit=sum((p+c)==2),both_absent=sum((p+c)==0),hits_parent=sum(p),hits_canonical=sum(c),hits=sum(p+c),lists=len(t)*2,gained_lists=sum(p>p0)+sum(c>c0),lost_lists=sum(p<p0)+sum(c<c0),improved_queries=sum((p+c)>(p0+c0)),worsened_queries=sum((p+c)<(p0+c0)),**interval(t,(p+c)/2,'hit'),**interval(t,(p+c-p0-c0)/2,'delta'),**interval(t,c-p,'C_minus_P'))
  assert a['gained_lists']-a['lost_lists']==a['hits']-sum(p0+c0)
  comp.append(a)
def summary(d,scope,co):
 u=d[d.primary==1];v=d[(d.available==1)&(d.omit==0)];diff=d[d['diff']==1];m=d[d.model_eligible==1]
 for name,t in [('all_active',d),('unique_ECFP4',u),('unique_ECFP4_with_opportunity',u[u.available==1]),('drawings_differ',diff),('same_strings_control',d[d['diff']==0]),('unique_ECFP4_diff',u[u.ECFP4_diff==1]),('fp_opportunity',d[d.fp_opportunity==1]),('strict',d[d.strict==1]),('strict_opportunity',d[(d.strict==1)&(d.fp_opportunity==1)]),('all_opportunity',v),('unchanged_opportunity',v[v['diff']==0]),('paired_models',m),('paired_samekey',m[m.same_key==1]),('paired_unique',m[m.unique==1]),('paired_clear',m[m.clear==1]),('paired_chem_identical',m[m.chem_collision==1]),('paired_chem_different',m[m.chem_collision==0]),('paired_no_myt',m[m.eaid!='13458_1']),('paired_no_nlrp3',m[m.eaid!='12293_1']),('paired_neither',m[~m.eaid.isin(['12293_1','13458_1'])]),('paired_conservative',m[m.conservative==1]),('primary_conservative',u[u.conservative==1])]:add(t,scope,co,name)
def table(g):
 m=g[g.model_eligible==1];u=g[g.primary==1]
 a=dict(queries=len(g),unique_ecfp4=len(u),diff=g['diff'].sum(),opportunities=g.available.sum(),unique_diff=u['diff'].sum(),changes=u.ECFP4_changed.sum(),changed_same_count=(u.ECFP4_changed-u.ECFP4_count).sum(),only_parent=u.ECFP4_Ponly.sum(),only_canonical=u.ECFP4_Conly.sum(),fp_opportunity=g.fp_opportunity.sum(),model_queries=len(m),model_lists=len(m)*2)
 for method in methods[:3]+['ChemAtom']:
  a[method+'_hits']=(m[method+'_hitP']+m[method+'_hitC']).sum()
  a[method+'_changed']=m[method+'_changed'].sum()
 return a
for scenario in ['run','dedup']:
 x=pd.read_csv(base/'metrics'/scenario/'queries.csv.gz')
 assert x.omit.max()==0
 for co,g in x.groupby('cohort'):
  for m in methods:
   assert g.loc[g['diff'].eq(0),m+'_repl'].eq(0).all()
  summary(g,scenario,co)
  if co=='heldout':summary(g[~g.eaid.isin(['13043_1','13458_1'])],scenario+'_metadata',co)
  for assay,z in g.groupby('assay'):
   pan.append(dict(scenario=scenario,cohort=co,assay=assay,**table(z)))
   if g.assay.nunique()>1:loo.append(dict(scenario=scenario,cohort=co,excluded=assay,**table(g[g.assay!=assay])))
 if scenario=='run':
  x[x.primary.eq(1)&x.ECFP4_switch.eq(1)].loc[:,['patent','assay','cid','nM','same_key','strict','ECFP4_activeP','ECFP4_activeC','ECFP4_Pvalue','ECFP4_Cvalue','ECFP4_hitP','ECFP4_hitC','ChemBERTa_hitP','ChemBERTa_hitC','MoLFormer_hitP','MoLFormer_hitC']].to_csv(out/'switches.csv',index=False)
  data=x[x.model_eligible.eq(1)]
  depths=[]
  for d in [5,10,20]:
   for m in methods[:4]:
    col=m+('_'+str(d) if d!=10 else '')+'_'
    a=data[[col+'hitP',col+'hitC']].dropna()
    depths.append(dict(depth=d,method=m,queries=len(a),hits=int(a.sum().sum()),lists=2*len(a),pct=100*a.mean().mean()))
  pd.DataFrame(depths).to_csv(out/'budget.csv',index=False)
for rows,fn in [(pop,'population'),(comp,'methods'),(pan,'by_panel'),(loo,'leave_one_out')]:
 pd.DataFrame(rows).to_csv(out/(fn+'.csv'),index=False,float_format='%.7g')
print('Complete',len(pop),len(comp))
