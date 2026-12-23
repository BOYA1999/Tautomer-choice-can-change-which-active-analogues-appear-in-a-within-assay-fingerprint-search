"""Check the October source records. Contrast estimates within each patent only."""
import json
import pandas as pd
from select_extension import B, O, ev, old, r10, norm, ids, dump
R=B/'run'
s=pd.read_csv(O/'selected_rows.csv.gz')
w=pd.read_csv(O/'patent_structures.csv.gz')
f=pd.read_csv(old/'patent.tsv.gz',sep='\t',usecols=['rsid','mid','key','IC50','Ki','entrydoi','patent','uniprot','smiles'])
k=s.merge(f,on='rsid',how='left',suffixes=('','_old'),validate='1:1')
k=k.merge(w[['panel','mid','key','smiles']],on=['mid','panel'],how='left',suffixes=('_old',''),validate='m:1')
for n in ['mid','entrydoi','key','smiles','uniprot']:
 assert k[n].eq(k[n+'_old']).all(), n
assert k.raw_patent.map(norm).eq(k.patent.map(norm)).all()
assert k.nM.eq(pd.to_numeric(k.IC50.where(k.endpoint=='IC50',k.Ki),errors='coerce')).all()
assert k.eaid.eq(k.eaid_old).all()
assert set(w.mid)==set(s.mid)
assert s.groupby(['panel','mid']).nM.median().sort_index().eq(w.set_index(['panel','mid']).nM.sort_index()).all()
assert w.mid.is_unique
pairs=set()
shared_blocks=set()
ach=set()
for pid,g in w.groupby('panel'):
 keys,h=ids(g)
 shared_blocks.update(pairs&keys)
 assert not pairs&keys and not ach&h
 pairs.update(keys)
 ach.update(h)
d=dict(verified_rows=len(k),verified_medians=len(w),matched_fields=['RSID','EAID','monomer','entry DOI','normalised US publication','SMILES','InChIKey','reviewed accession','value for selected endpoint'],between_panel_block_overlap=len(shared_blocks),between_panel_achiral_overlap=int(w.groupby('achiral').panel.nunique().gt(1).sum()),between_panel_mid_overlap=int(w.groupby('mid').panel.nunique().gt(1).sum()),identifiers_verified=True)
dump(d,O/'source_crosscheck.json')
print(d)

q=pd.read_csv(R/'queries.csv.gz')
assert q.compound.is_unique and set(q.compound)==set(w[w.active].compound)
t=pd.read_csv(R/'boundary_ties.csv')
assert set(t.compound)==set(q[q.ECFP4_diff.eq(1)&q.available.eq(1)].compound)
assert json.loads((R/'validation.json').read_text())['passed']
a=pd.read_csv(r10/'metrics/run/queries.csv.gz')
b=pd.read_csv(ev/'patent_rankings.csv.gz').rename(columns={'unique_first':'primary','fp_changed':'ECFP4_diff','active_change':'ECFP4_changed','active_number':'ECFP4_count','switch':'ECFP4_switch','better_P':'ECFP4_hitP','better_C':'ECFP4_hitC'})
b['uniprot']=b.assay.str.split('_').str[-2]
def base(group):
 p=group[group.primary==1]
 u=p[(p.ECFP4_diff==1)&(p.available==1)]
 z=dict(all_queries=len(group),all_changed=group.ECFP4_changed.sum(),all_switches=group.ECFP4_switch.sum(),
    primary=len(p),primary_diff=p.ECFP4_diff.sum(),primary_changed=p.ECFP4_changed.sum(),primary_count=p.ECFP4_count.sum(),
    primary_available=p.available.sum(),primary_hitP=p.ECFP4_hitP.sum(),primary_hitC=p.ECFP4_hitC.sum(),primary_switches=p.ECFP4_switch.sum(),
    fp_opportunity=len(u),fp_hitP=u.ECFP4_hitP.sum(),fp_hitC=u.ECFP4_hitC.sum())
 return z
def extended(group):
 z=base(group)
 m=group[group.model_eligible==1]
 z.update(model_n=len(m),model_lists=2*len(m),model_panels=m.assay.nunique(),
          model_samekey=m.same_key.sum(),model_chemloss=m.chem_loss.sum(),model_molloss=m.mol_loss.sum(),
          model_primary=m.primary.sum(),model_unique_all=m['unique'].sum())
 for name in ['ECFP4','ChemBERTa','MoLFormer']:
  for key in ['changed','count','hitP','hitC','switch']:
   z['model_'+name+'_'+key]=m[name+'_'+key].sum()
 return z
paired=[]
summ=[]
for version,frame in [('R9',b),('R10',a),('extension',q)]:
 for (protein,panel),g in frame[frame.uniprot.isin(q.uniprot)].groupby(['uniprot','assay']):
  paired.append(dict(uniprot=protein,version=version,assay=panel,**base(g)))
  if version=='extension':
   summ.append(dict(uniprot=protein,assay=panel,target=g.target.iloc[0],**extended(g)))
pa=pd.DataFrame(paired).sort_values(['uniprot','version'],key=lambda col:col.map({'R9':0,'R10':1,'extension':2}) if col.name=='version' else col)
assert pa[pa.version=='R10'].uniprot.nunique()==q.uniprot.nunique()
pa.to_csv(O/'paired_panels.csv',index=False)
pd.DataFrame(summ).to_csv(O/'extension_panels.csv',index=False)
subsets={'all':q,'omit_Q01538':q[q.uniprot!='Q01538'],'conservative':q[q.conservative==1],
         'Q96P20':q[q.uniprot=='Q96P20'],'Q96PD7':q[q.uniprot=='Q96PD7']}
summary=pd.DataFrame([dict(subset=name,panels=g.assay.nunique(),**extended(g)) for name,g in subsets.items()])
summary.to_csv(O/'summary.csv',index=False)
print(summary.set_index('subset').T.to_string())
print(pa[pa.uniprot.isin(['Q96P20','Q96PD7'])].to_string(index=False))
print(pa.groupby('version')[['primary','primary_changed','primary_switches','fp_opportunity']].sum())

# Matched accession check. Keep the units of measurement separate.
matched=pa.pivot_table(index='uniprot',columns='version',values=['primary','primary_diff','primary_changed','primary_switches','fp_opportunity'],aggfunc='sum')
assert not matched.isna().any().any()
assert not pa.duplicated(['uniprot','version']).any()
matched.columns=['_'.join(x) for x in matched.columns]
matched['annotation_conflict']=(matched.index=='Q01538')
matched['changed_in_R10_and_extension']=(matched.primary_changed_R10>0)&(matched.primary_changed_extension>0)
matched['informative_for_switch_in_both']=(matched.fp_opportunity_R10>0)&(matched.fp_opportunity_extension>0)
matched.to_csv(O/'matched_accessions.csv')
print(matched[['changed_in_R10_and_extension','informative_for_switch_in_both']].loc[lambda z: z.any(axis=1)])
