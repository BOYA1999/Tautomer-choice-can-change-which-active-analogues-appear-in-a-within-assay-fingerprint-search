"""Verify October membership using source rows instead of relying on linkage files alone."""
from extract import *
import pandas as pd
s=pd.read_csv(O/'selected_rows.csv.gz')
w=pd.read_csv(O/'patent_structures.csv.gz')
f=pd.read_csv(old/'patent.tsv.gz',sep='\t',usecols=['rsid','mid','key','IC50','Ki','entrydoi','patent','uniprot','smiles'])
k=s[s.cohort.eq('heldout')].merge(f,on='rsid',how='left',suffixes=('','_old'),validate='1:1')
k=k.merge(w[['panel','mid','key','smiles']],on=['mid','panel'],how='left',suffixes=('_old',''),validate='m:1')
for n in ['mid','entrydoi','key','smiles','uniprot']:assert k[n].eq(k[n+'_old']).all()
assert k.raw_patent.map(norm).eq(k.patent.map(norm)).all()
assert k.nM.eq(pd.to_numeric(k.IC50.where(k.endpoint=='IC50',k.Ki),errors='coerce')).all()
assert k.eaid.eq(k.eaid_old).all()
assert len(k)==s.cohort.eq('heldout').sum() and len(k)>0
s2=s[s.cohort.eq('temporal')]
assert len(s2)>0 and not s2.rsid.isin(pd.read_csv(I/'oct_ids.txt',header=None)[0]).any()
assert not s2.raw_patent.map(norm).isin((I/'old_patents.txt').read_text().split()).any()
assert not s2.entrydoi.str.lower().isin((I/'oct_dois.txt').read_text(encoding='utf8').split()).any()
assert s2.eaid_old.isna().all()
assert not set(s2.eaid)&set(pd.read_csv(I/'rsid_eaids_202610.tsv',sep='\t',usecols=[1]).iloc[:,0])
assert set(w.mid)==set(s.mid)
for kname,ids in [('MID',w.mid),('input_key',w.source_block),('standard',w.achiral)]:
 assert w.groupby(ids).panel.nunique().max()==1
pairs=set()
shared_blocks=set()
for pid,g in w.groupby('panel'):
 blocks=set(g.source_block)|set(g.p_key.str[:14])|set(g.c_key.str[:14])
 shared_blocks.update(pairs&blocks)
 assert not pairs&blocks
 pairs.update(blocks)
d=dict(temporal_new_records=len(s2),heldout_verified_prior_rows=len(k),matched_fields=['RSID','EAID','monomer','entry DOI','normalised US publication','SMILES','InChIKey','reviewed accession','value for selected endpoint'],between_panel_block_overlap=len(shared_blocks),between_panel_achiral_overlap=int(w.groupby('achiral').panel.nunique().gt(1).sum()),between_panel_mid_overlap=int(w.groupby('mid').panel.nunique().gt(1).sum()),identifiers_verified=True)
dump(d,O/'source_crosscheck.json')
print(d)
