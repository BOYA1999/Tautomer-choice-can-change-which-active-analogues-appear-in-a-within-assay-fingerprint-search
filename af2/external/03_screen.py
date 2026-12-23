"""Screen patent panels before structure processing, independent of rankings."""
from pathlib import Path
import pandas as pd, numpy as np,re,csv,json,sys
B=Path(__file__).resolve().parent
I=B/'intermediate'
O=B/'evidence'
O.mkdir(exist_ok=True)
def norm(s):
 m=re.fullmatch(r'US(\d{7,11})(?:[AB]\d)?',re.sub(r'[-,\s]','',str(s).upper()))
 return 'US'+str(int(m[1])) if m else ''
def panels(d):
 g=d.groupby('panel',sort=True)
 z=g.agg(n=('mid','size'),active=('active','sum'),patent=('patent','first'),eaid=('eaid','first'),uniprot=('uniprot','first'),target=('target','first'),endpoint=('endpoint','first'),pubdate=('pubdate','first'),entrydoi=('entrydoi','first'),org=('org','first'),new_target=('new_target','first')).reset_index()
 return z[(z.n>=40)&(z.active>=10)&(z.n-z.active>=10)].sort_values(['n','panel'],ascending=[False,True])
def screen():
 p=pd.read_csv(I/'patent_ids.csv')
 prev=set(p.patent_id.map(norm))-{''}
 assert sum(p.patent_id.str.startswith('US'))==sum(p.patent_id.map(norm).ne(''))
 prior=set(pd.read_csv(I/'prior_accessions.csv').accession)
 f=pd.read_csv(I/'patent.tsv.gz',sep='\t',dtype=str,keep_default_na=False)
 f=f[(f.source=='US Patent')&(f.reviewed.str.endswith('_HUMAN'))&f.uniprot.str.fullmatch('[A-Z0-9]{6}|[A-Z0-9]{10}')].copy()
 assert f.rsid.is_unique
 log={}
 def record(id,d,ident='patent'):
  log[id]=[int(len(d)),int(d[ident].nunique())]
  print(id,log[id],flush=True)
 record('US single reviewed human chain with Ki or IC50',f)
 f['raw_patent']=f.patent
 f['patent']=f.raw_patent.map(norm)
 f=f[f.patent.ne('') & ~f.patent.isin(prev)]
 record('recognised patent absent from ChEMBL 37',f)
 f=f[f.mid.str.fullmatch('[0-9]+')&f.smiles.ne('')&f.key.str.fullmatch('[A-Z]{14}-[A-Z]{10}-[A-Z]')&f.target.ne('')].copy()
 f['source_block']=f.key.str[:14]
 old=set((I/'chembl.blocks').read_text(encoding='ascii').splitlines())
 print('old blocks',len(old),flush=True)
 f=f[~f.source_block.isin(old & set(f.source_block))].copy()
 del old
 record('source block also absent',f)
 m=pd.read_csv(I/'rsid_eaids.tsv',sep='\t',dtype=str)
 m.columns=['rsid','eaid']
 assert m.rsid.is_unique
 f=f.merge(m,how='inner',validate='one_to_one',on='rsid')
 del m
 a=pd.read_csv(I/'Assays.tsv',sep='\t',dtype=str,quoting=csv.QUOTE_NONE,keep_default_na=False,encoding_errors='replace')
 a['eaid']=a.ENTRYID+'_'+a.ASSAYID
 a=a[~a.duplicated('eaid',keep=False)&a.DESCRIPTION.str.strip().ne('')]
 f=f[f.eaid.isin(a.eaid)&~f.target.str.contains(r'(?i)mutant|mutation|variant|\b[A-Z]\d{2,4}[A-Z]\b')].copy()
 record('one assay mapping with description and target-name screen',f)
 f=f[~f.mid.isin(f.groupby('mid').smiles.nunique().loc[lambda s:s>1].index)&~f.mid.isin(f.groupby('mid').key.nunique().loc[lambda s:s>1].index)].copy()
 f['new_target']=~f.uniprot.isin(prior)
 f=f.melt(id_vars=[n for n in f if n not in ['Ki','IC50']],value_vars=['Ki','IC50'],var_name='endpoint',value_name='raw')
 f['nM']=pd.to_numeric(f.raw,errors='coerce')
 f=f[f.nM.gt(0)&np.isfinite(f.nM)].copy()
 record('positive exact endpoint records',f)
 f['panel']=f.patent+'_'+f.eaid+'_'+f.uniprot+'_'+f.endpoint
 f=f[~f.panel.isin(f.groupby('panel').target.nunique().loc[lambda s:s!=1].index)].copy()
 f['mid']=f.mid.astype(int)
 f['rsid']=f.rsid.astype(int)
 f=f.sort_values(['panel','mid','rsid'])
 g=f.drop_duplicates(['panel','mid']).drop(columns=['nM','raw','rsid']).merge(f.groupby(['panel','mid']).nM.median().reset_index(),on=['panel','mid'],validate='one_to_one')
 g['active']=g.nM.le(1000)
 record('monomer-panel medians',g)
 s=panels(g)
 g=g[g.panel.isin(s.panel)]
 print('eligible before structure filters',len(s),'patents',s.patent.nunique(),'targets',s.uniprot.nunique(),'new',s[s.new_target].uniprot.nunique(),'rows',len(g),'unique',g.smiles.nunique(),flush=True)
 print(s[['n','active','patent','eaid','uniprot','target','endpoint']].head(8).to_string(index=False))
 g.to_csv(I/'eligible.csv.gz',index=False)
 s.to_csv(I/'prior_to_prep.csv',index=False)
 f[f.panel.isin(s.panel)].to_csv(I/'source.csv.gz',index=False)
 a[a.eaid.isin(s.eaid)].to_csv(I/'descriptions.csv',index=False)
 (O/'screen.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':screen()