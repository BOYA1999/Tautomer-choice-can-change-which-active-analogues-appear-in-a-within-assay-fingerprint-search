"""Apply the shared preparation routine and construct the external cohort."""
from pathlib import Path
import pandas as pd, numpy as np, re, json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
B=Path(__file__).resolve().parent
I=B/'intermediate'
O=B/'evidence'
def get(code):
 sys.path.insert(0,str(Path(code).resolve()))
 global make
 make=importlib.import_module('02_structures').prepare
def one(s):return make(s)
def collide(g,k,h):
 return g.source_block.isin(k)|g.p_key.str[:14].isin(k)|g.c_key.str[:14].isin(k)|g.achiral.isin(h)
def ids(d):
 return (set(d.source_block)|set(d.p_key.str[:14])|set(d.c_key.str[:14]),set(d.achiral))
def main(path,jobs):
 g=pd.read_csv(I/'eligible.csv.gz')
 source=pd.read_csv(I/'source.csv.gz')
 source['rep']=source.groupby(['panel','mid']).rsid.transform('size')
 g=g.merge(source.groupby(['panel','mid'],as_index=False).agg(n_rows=('rep','max'),low=('nM','min'),high=('nM','max')),on=['panel','mid'],validate='one_to_one')
 sm=list(g.smiles.unique())
 print('Preparing',len(sm),flush=True)
 with ProcessPoolExecutor(max_workers=jobs,initializer=get,initargs=(path/'code',)) as workers:
  reps=list(workers.map(one,sm,chunksize=36))
 d=pd.DataFrame([i or {} for i in reps])
 d['smiles']=sm
 d.to_csv(I/'prepared.csv.gz',index=False)
 g=g.merge(d,on='smiles',validate='many_to_one')
 r=g[g.parent.notna()&g.p_key.fillna('').ne('')&g.c_key.fillna('').ne('')].copy()
 print('usable',len(r),flush=True)
 old=set((I/'chembl.blocks').read_text(encoding='ascii').splitlines())
 seen=old&(set(r.source_block)|set(r.p_key.str[:14])|set(r.c_key.str[:14]))
 r=r[~collide(r,seen,set())]
 del old
 print('unseen in ChEMBL after preparation',len(r),flush=True)
 pre=pd.concat([pd.read_csv(f/'structures.csv').query('reason=="kept"') for f in [path/'results',path/'results/repeat']])
 r=r[~collide(r,*ids(pre))]
 print('unseen in original study',len(r),flush=True)
 a=pd.read_csv(I/'descriptions.csv',keep_default_na=False).set_index('eaid')
 # Additional flags for heterogeneity checks. Preserve the full cohort.
 variants=r'(?i)(?:\bmutant\w*|\bmutation\w*|\bvariant\w*|\b[ACDEFGHIKLMNPQRSTVWY]\d{2,4}[ACDEFGHIKLMNPQRSTVWY]\b|\bmutated\b)'
 a['variant']=(a.ASSAY_NAME+' '+a.DESCRIPTION).str.contains(variants)
 counts=r.groupby('panel').size().sort_values(ascending=False)
 priority=sorted(counts.index,key=lambda x:(-counts[x],x))
 out=[];flow=[];used=set();pat=set();blocks=set();ach=set()
 for p in priority:
  z=r[r.panel==p].copy()
  first=z.iloc[0]
  u=z[~collide(z,blocks,ach)].copy()
  act=int(u.active.sum())
  if first.uniprot in used:reason='prior_accession_selected'
  elif first.patent in pat:reason='prior_patent_selected'
  elif len(u)<40 or act<10 or len(u)-act<10:reason='size_or_activity'
  else:
   reason='selected'
   out.append(u)
   used.add(first.uniprot);pat.add(first.patent)
   k,h=ids(u);blocks|=k;ach|=h
  flow.append(dict(panel=p,n_pre=len(z),n_after=len(u),active_after=act,reason=reason))
 pd.DataFrame(flow).to_csv(O/'panel_screen.csv',index=False)
 w=pd.concat(out).sort_values(['panel','mid'])
 assert not collide(w,*ids(pre)).any()
 assert w.mid.is_unique and w.patent.nunique()==w.uniprot.nunique()==w.panel.nunique()
 w['multi_value']=w.low.ne(w.high)
 w['description_flag']=w.eaid.map(a.variant)
 w['any_multi']=w.groupby('panel').multi_value.transform('max')
 w['conservative']=(~w.any_multi)&(~w.description_flag)
 w['assay']=w.panel
 w['compound']='BDBMID'+w.mid.astype(str)
 w['set']='E'
 w['source_smiles']=w.smiles
 w['ikey']=w.key
 w.to_csv(O/'patent_structures.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 rows=source.merge(w[['panel','mid']],on=['panel','mid'],validate='many_to_one')
 rows[['panel','mid','rsid','entrydoi','raw_patent','pubdate','endpoint','nM','eaid','uniprot']].to_csv(O/'selected_rows.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 table=w.groupby('panel',as_index=False).agg(n=('mid','size'),active=('active','sum'),patent=('patent','first'),entrydoi=('entrydoi','first'),eaid=('eaid','first'),target=('target','first'),uniprot=('uniprot','first'),endpoint=('endpoint','first'),new_target=('new_target','first'),publication=('pubdate','first'),multi_value=('multi_value','sum'),any_multi=('any_multi','first'),description_flag=('description_flag','first'),conservative=('conservative','first'))
 table['assay_name']=table.eaid.map(a.ASSAY_NAME)
 table.to_csv(O/'panel_descriptors.csv',index=False)
 print(pd.DataFrame(flow).reason.value_counts(),flush=True)
 print('selected',len(table),'rows',len(rows),'compounds',len(w),'active',w.active.sum(),'changed',(w.active&w.same_fp.eq(False)).sum(),flush=True)
 print(table.groupby(['new_target','conservative','description_flag']).agg(n=('n','sum'),queries=('active','sum'),panels=('n','count')),flush=True)
 print(table.sort_values('n',ascending=False)[['patent','n','target','multi_value','description_flag']].head(9),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))