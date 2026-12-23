"""Verify common samples, switches, the conditional selection effects and alternate budgets."""
from pathlib import Path
import numpy as np, pandas as pd
B=Path(__file__).resolve().parents[1];O=B/'output'
out=[]
for t in ['run','dedup']:
 folder=B/'metrics'/t
 q=pd.read_csv(folder/'queries.csv.gz');chem=pd.read_csv(folder/'chemistry.csv.gz');ties=pd.read_csv(folder/'boundary_ties.csv')
 sel=q[q.model_eligible.eq(1)].copy()
 chem=chem[chem.model_eligible.eq(1)]
 f=sel.merge(chem[['assay','compound','strict_identity']],on=['assay','compound'],validate='one_to_one')
 assert len(f)==len(sel)
 for subset,g in [('all',f),('strict_chemistry',f[f.strict_identity.eq(1)]),('primary_switch',f[f.primary.eq(1)&f.ECFP4_switch.eq(1)]),('any_tie_order',f[f.compound.isin(ties[ties.primary.eq(1)&ties.forced_switch.eq(1)].compound)]),('unchanged_active_count_switch',f[f.primary.eq(1)&f.ECFP4_switch.eq(1)&f.ECFP4_count.eq(0)])]:
  for method in ['ECFP4','ChemBERTa','MoLFormer','ChemAtom']:
   hits=g[[method+'_hitP',method+'_hitC']].values
   ref=g[['ECFP4_hitP','ECFP4_hitC']].values
   out.append(dict(dataset=t,subset=subset,method=method,panels=g.assay.nunique(),queries=len(g),lists=hits.size,hits=hits.sum(),gains=(hits>ref).sum(),losses=(hits<ref).sum(),both_missing=(hits.sum(axis=1)==0).sum(),different_active=g[method+'_changed'].sum()))
 frame=pd.DataFrame(out)
 a=frame.loc[frame.dataset.eq(t)&frame.method.eq('ECFP4')].set_index('subset')
 assert a.at['primary_switch','queries']==len(f[f.primary.eq(1)&f.ECFP4_switch.eq(1)])
 assert a.at['any_tie_order','queries']<=a.at['primary_switch','queries']
print(frame[frame['dataset'].eq('run') & frame.subset.isin(['primary_switch','strict_chemistry'])])
frame.to_csv(O/'paired_checks.csv',index=False)

