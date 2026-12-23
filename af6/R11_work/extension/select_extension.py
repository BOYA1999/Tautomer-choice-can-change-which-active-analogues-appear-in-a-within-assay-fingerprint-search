"""Reconstruct the R10 screen, then select a further disjoint panel for represented accessions."""
import os, sys, re, json, csv
from pathlib import Path
from functools import lru_cache
sys.dont_write_bytecode=True
B=Path(__file__).resolve().parent
project=B.parents[1]
r10=Path(os.environ.get('R10',project/'R10_work')).resolve()
I=Path(os.environ.get('R10_INDEX',r10/'intermediate')).resolve()
O=B/'output'
O.mkdir(exist_ok=True)
prev=Path(os.environ.get('AF2',project.parent/'af2')).resolve()
old=Path(os.environ.get('OCT_INDEX',prev/'external/intermediate')).resolve()
ev=prev/'external/evidence'
@lru_cache(None)
def norm(s):
 m=re.fullmatch(r'US(\d{7,11})(?:[AB]\d)?',re.sub(r'[-,\s]','',str(s).upper()))
 return 'US'+str(int(m[1])) if m else ''
def dump(d,p):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,default=int),encoding='utf8')

import pandas as pd, numpy as np, sys,importlib
from concurrent.futures import ProcessPoolExecutor
def loadref():
 sys.path.insert(0,str(prev/'code'))
 global prepare
 prepare=importlib.import_module('02_structures').prepare
def one(s):return prepare(s)
def ids(d):
 return (set(d.source_block)|set(d.p_key.str[:14])|set(d.c_key.str[:14]),set(d.achiral))
def collide(d,k,h):
 return d.source_block.isin(k)|d.p_key.str[:14].isin(k)|d.c_key.str[:14].isin(k)|d.achiral.isin(h)
def assays(ver):
 a=pd.read_csv(I/f'Assays_{ver}.tsv',sep='\t',dtype=str,quoting=csv.QUOTE_NONE,keep_default_na=False,encoding_errors='replace')
 a['eaid']=a.ENTRYID+'_'+a.ASSAYID
 return a
def mappings(ver):
 d=pd.read_csv(I/f'rsid_eaids_{ver}.tsv',sep='\t',names=['rsid','eaid'],header=0,dtype={'rsid':'int64','eaid':str})
 assert d.rsid.is_unique
 return d.set_index('rsid').eaid
def run():
 prior=pd.read_csv(ev/'patent_structures.csv.gz',keep_default_na=False)
 sel=pd.read_csv(ev/'selected_rows.csv.gz')
 ch_docs=set(pd.read_csv(ev/'patent_ids.csv').patent_id.map(norm))-{''}
 assert ch_docs
 ch_access=set(pd.read_csv(ev/'prior_accessions.csv').accession)
 orig=pd.concat([pd.read_csv(v/'structures.csv').query("reason=='kept'") for v in [prev/'results',prev/'results/repeat']])
 octdocs=set((I/'old_patents.txt').read_text().split());octdoi=set((I/'oct_dois.txt').read_text(encoding='utf8').split())
 f=pd.read_csv(I/'pat.tsv.gz',sep='\t',dtype=str,keep_default_na=False)
 f.rsid=f.rsid.astype(int);f['raw_patent']=f.patent;f.patent=f.patent.map(norm)
 flow=[]
 def rec(stage,d):
  u=dict(stage=stage,n=len(d),US_docs=d.patent.nunique(),eaids=d.eaid.nunique() if 'eaid' in d else None,panels=d.panel.nunique() if 'panel' in d else None)
  if 'cohort' in d:
   for tag in ('heldout',):
    t=d[d.cohort==tag]
    u[tag]=len(t);u[tag+'_patents']=t.patent.nunique();u[tag+'_panels']=t.panel.nunique() if 'panel' in d else None
  print(stage,len(d),u.get('temporal'),u.get('heldout'),flush=True);flow.append(u)
 f=f[(f.source=='US Patent')&f.reviewed.str.endswith('_HUMAN')&f.uniprot.str.fullmatch('[A-Z0-9]{6}|[A-Z0-9]{10}')&f.patent.ne('')].copy()
 rec('Human reviewed single chain US Ki/IC50 fields and recognised patent',f)
 f=f[~f.rsid.isin(pd.read_csv(I/'nonunique_rsid.txt',header=None)[0])].copy()
 rec('Unique RSID in full December patents file',f)
 m=mappings('202612');f['eaid']=f.rsid.map(m);del m
 a=assays('202612');a=a[~a.duplicated('eaid',keep=False)&a.DESCRIPTION.str.strip().ne('')].set_index('eaid')
 f=f[f.eaid.isin(a.index)].copy()
 rec('Mapped with unique nonempty assay description',f)
 m=mappings('202610')
 f['eaid_old']=f.rsid.map(m)
 foct=f.rsid.isin(pd.read_csv(I/'oct_ids.txt',header=None)[0])
 f=f[f.patent.isin(octdocs)&foct&f.eaid_old.eq(f.eaid)&f.entrydoi.str.lower().isin(octdoi)].copy()
 f['cohort']='heldout'
 del m
 rec('Stable October identifiers',f)
 f=f[~f.patent.isin(ch_docs)&~f.patent.isin(prior.patent)&~f.eaid.isin(prior.eaid)&~f.rsid.isin(sel.rsid)&~f.entrydoi.str.lower().isin(prior.entrydoi.str.lower())&~f.eaid.str.split('_').str[0].isin(prior.eaid.str.split('_').str[0])].copy()
 rec('Remove R9 publications, entries, assays, RSIDs and ChEMBL 37 patents',f)
 f=f[f.mid.str.fullmatch(r'\d+')&f.smiles.ne('')&f.key.str.fullmatch('[A-Z]{14}-[A-Z]{10}-[A-Z]')&f.target.ne('')&~f.target.str.contains(r'(?i)mutant|mutation|variant|\b[A-Z]\d{2,4}[A-Z]\b')].copy()
 f.mid=f.mid.astype(int);f['source_block']=f.key.str[:14]
 ch=set((old/'chembl.blocks').read_text(encoding='ascii').splitlines());assert ch
 k,h=ids(pd.concat([prior,orig]))
 f=f[~f.mid.isin(prior.mid)&~f.source_block.isin(ch&set(f.source_block))&~f.source_block.isin(k)].copy()
 for v in ['smiles','key']:f=f[~f.mid.isin(f.groupby('mid')[v].nunique().loc[lambda x:x>1].index)]
 rec('Valid structures and targets, no R9 MID or R9/ChEMBL source overlap',f)
 f['new_target']=~f.uniprot.isin(ch_access|set(prior.uniprot))
 f=f.melt(id_vars=[n for n in f if n not in ['Ki','IC50']],value_vars=['Ki','IC50'],var_name='endpoint',value_name='raw')
 f['nM']=pd.to_numeric(f.raw,errors='coerce')
 f=f[f.nM.gt(0)&np.isfinite(f.nM)].copy()
 f['panel']=f.patent+'_'+f.eaid+'_'+f.uniprot+'_'+f.endpoint
 f=f[~f.panel.isin(f.groupby('panel').target.nunique().loc[lambda s:s!=1].index)].copy()
 f=f.sort_values(['panel','mid','rsid'])
 rec('Exact positive endpoint records',f)
 assert f.groupby('panel').cohort.nunique().max()==1
 g=f.drop_duplicates(['panel','mid']).drop(columns=['nM','raw','rsid']).merge(f.groupby(['panel','mid'],as_index=False).agg(nM=('nM','median'),low=('nM','min'),high=('nM','max'),n_rows=('nM','size')),on=['panel','mid'],validate='one_to_one')
 g['active']=g.nM.le(1000)
 rec('Panel-monomer medians',g)
 s=g.groupby('panel').agg(n=('mid','size'),active=('active','sum'),cohort=('cohort','first'),target=('target','first'),entrydate=('entrydate','first'),publication=('pubdate','first')).reset_index()
 s['eligible']=(s.n>=40)&(s.active>=10)&(s.n-s.active>=10)
 oldscreen=pd.read_csv(r10/'output/panel_screen.csv').query("cohort=='heldout'")
 assert set(s.loc[s.eligible,'panel'])==set(oldscreen.panel)
 more=pd.read_csv(r10/'output/patent_structures.csv.gz',keep_default_na=False)
 more_rows=pd.read_csv(r10/'output/selected_rows.csv.gz')
 inventory=s.loc[s.eligible].copy()
 inventory['selected_R10']=inventory.panel.isin(more.panel)
 inventory['same_accession']=inventory.panel.str.split('_').str[-2].isin(more.uniprot)
 inventory['used_document']=inventory.panel.str.split('_').str[0].isin(more.patent)
 inventory['consider']=~inventory.selected_R10 & inventory.same_accession & ~inventory.used_document
 inventory.to_csv(O/'panel_inventory.csv',index=False)
 g=g[g.panel.isin(inventory.loc[inventory.consider,'panel'])].copy()
 rec('Additional panels on represented accessions with distinct patents',g)
 sm=list(g.smiles.unique()); print('processing',len(sm),flush=True)
 with ProcessPoolExecutor(max_workers=int(os.environ.get('JOBS','10')),initializer=loadref) as pool:reps=list(pool.map(one,sm,chunksize=24))
 d=pd.DataFrame([i or {} for i in reps]);d['smiles']=sm
 g=g.merge(d,on='smiles',validate='many_to_one')
 r=g[g.parent.notna()&g.p_key.fillna('').ne('')&g.c_key.fillna('').ne('')].copy()
 rec('Successful R9 preparation',r)
 r=r[~collide(r,k|(ch&ids(r)[0]),h)].copy()
 assert r.groupby('panel').size().to_dict()==oldscreen[oldscreen.panel.isin(g.panel)].set_index('panel').n_pre.to_dict()
 rec('After R9 and ChEMBL 37 exclusions',r)
 kb,hb=ids(more);k|=kb;h|=hb
 used_mids=set(more.mid)|set(prior.mid)
 # Treat overlap at the entry or publication level as a full panel exclusion.
 prior=pd.concat([prior,more])
 sel=pd.concat([sel,more_rows])
 entries=set(prior.eaid.str.split('_').str[0])
 conflicts=set(r.loc[r.eaid.str.split('_').str[0].isin(entries)|r.entrydoi.str.lower().isin(prior.entrydoi.str.lower())|r.patent.isin(prior.patent),'panel'])
 conflicts.update(f[f.rsid.isin(sel.rsid)&f.panel.isin(r.panel)].panel)
 pre=r.groupby('panel').size().rename('n_after_R9').to_frame()
 r=r[~r.panel.isin(conflicts)&~r.mid.isin(used_mids)&~collide(r,k,h)].copy()
 rec('After R10 publication, entry, monomer and structure exclusions',r)
 pre['n_after_R10']=r.groupby('panel').size().reindex(pre.index,fill_value=0)
 pre['active_after_R10']=r.groupby('panel').active.sum().reindex(pre.index,fill_value=0)
 pre['entry_conflict']=pre.index.isin(conflicts)
 pre.to_csv(O/'prior_exclusions.csv')
 count=r.groupby('panel').size()
 priority=sorted(count.index,key=lambda x:(-count[x],x))
 out=[];screen=[];used=set();pat=set();blocks=set();ach=set();monomers=set()
 for pid in priority:
  z=r[r.panel==pid].copy();first=z.iloc[0]
  sub=z[~collide(z,blocks,ach)&~z.mid.isin(monomers)].copy()
  act=int(sub.active.sum())
  if first.uniprot in used:reason='accession_selected'
  elif first.patent in pat:reason='patent_selected'
  elif len(sub)<40 or act<10 or len(sub)-act<10:reason='size_or_activity'
  else:
   reason='selected';out.append(sub);used.add(first.uniprot);pat.add(first.patent)
   ks,hs=ids(sub);blocks|=ks;ach|=hs;monomers.update(sub.mid)
  screen.append(dict(panel=pid,cohort=first.cohort,n_pre=len(z),n_after=len(sub),active_after=act,reason=reason))
 pd.DataFrame(screen).to_csv(O/'panel_screen.csv',index=False)
 w=pd.concat(out).sort_values(['panel','mid']);rec('Selected one per US document and accession',w)
 assert w.mid.is_unique and w.patent.nunique()==w.uniprot.nunique()==w.panel.nunique()
 assert not blocks&(ch|k) and not ach&h
 variants=r'(?i)(?:\bmutant\w*|\bmutation\w*|\bvariant\w*|\b[ACDEFGHIKLMNPQRSTVWY]\d{2,4}[ACDEFGHIKLMNPQRSTVWY]\b|\bmutated\b)'
 a['variant']=(a.ASSAY_NAME+' '+a.DESCRIPTION).str.contains(variants)
 w['multi_value']=w.low.ne(w.high);w['description_flag']=w.eaid.map(a.variant);w['any_multi']=w.groupby('panel').multi_value.transform('max')
 w['conservative']=(~w.any_multi)&(~w.description_flag);w['assay']=w.panel;w['compound']='BDBMID'+w.mid.astype(str)
 w['set']='E';w['source_smiles']=w.smiles;w['ikey']=w.key
 w['cohort']='extension'
 w.to_csv(O/'patent_structures.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 rows=f.merge(w[['panel','mid']],on=['panel','mid'],validate='many_to_one')
 rows['cohort']='extension'
 rows[['cohort','panel','mid','rsid','entrydoi','raw_patent','pubdate','entrydate','endpoint','raw','nM','eaid','eaid_old','uniprot']].to_csv(O/'selected_rows.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 table=w.groupby('panel',as_index=False).agg(cohort=('cohort','first'),n=('mid','size'),active=('active','sum'),patent=('patent','first'),entrydoi=('entrydoi','first'),eaid=('eaid','first'),target=('target','first'),uniprot=('uniprot','first'),endpoint=('endpoint','first'),new_target=('new_target','first'),publication=('pubdate','first'),entry_date=('entrydate','first'),multi_value=('multi_value','sum'),any_multi=('any_multi','first'),description_flag=('description_flag','first'),conservative=('conservative','first'))
 table['assay_name']=table.eaid.map(a.ASSAY_NAME);table['prior_patent_target']=table.uniprot.isin(prior.uniprot)
 table.to_csv(O/'panel_descriptors.csv',index=False)
 a.loc[table.eaid].to_csv(O/'assay_descriptions.csv')
 pd.DataFrame(flow).to_csv(O/'flow.csv',index=False)
 audit=dict(used_entries=len(set(w.eaid.str.split('_').str[0])&entries),used_dois=len(set(w.entrydoi.str.lower())&set(prior.entrydoi.str.lower())),ch_docs=len(pat&ch_docs),r9_r10_docs=len(pat&set(prior.patent)),r9_r10_rsids=len(set(rows.rsid)&set(sel.rsid)),r9_r10_eaid=len(set(w.eaid)&set(prior.eaid)),r9_r10_mid=len(set(w.mid)&set(prior.mid)),old_blocks=len(blocks&k),ch_blocks=len(blocks&ch),old_achiral=len(ach&h),accessions_reused_in_R9_or_R10_patent=len(used&set(prior.uniprot)),accessions_reused_in_R9_ChEMBL=len(used&ch_access))
 assert all(v==0 for key,v in audit.items() if not key.startswith('accessions_'))
 assert set(w.uniprot)<=set(more.uniprot)
 assert w.groupby('eaid').panel.nunique().max()==1
 assert w.groupby('source_block').panel.nunique().max()==1 and w.groupby('achiral').panel.nunique().max()==1
 assert not set(w.panel)&set(prior.panel)
 dump(audit,O/'overlap.json');print(audit);print(table.groupby('cohort').agg(n=('n','sum'),active=('active','sum'),panels=('panel','size')))
if __name__=='__main__':run()

