"""Index patents, compound connectivity and earlier target IDs from ChEMBL 37, read-only."""
from pathlib import Path
from contextlib import closing
import csv,gzip,sys,hashlib,sqlite3,shutil,tarfile,tempfile,json,re
import pandas as pd
base=Path(__file__).resolve().parent
def rebuild(db,old,out):
 with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
  assert db.execute("select name from version where lower(name)='chembl_37'").fetchone()
  ids=set()
  for pre in [old,old/'repeat']:
   part=pd.read_csv(pre/'assay_selection.csv')
   ids.update(part.loc[part.selected,'target'])
  assert ids
  pats=pd.read_sql_query("select chembl_id,patent_id,src_id,doi from docs where patent_id is not null order by chembl_id",db)
  pats.to_csv(out/'patent_ids.csv',index=False)
  print('docs',len(pats),pats.src_id.value_counts().to_dict(),flush=True)
  targets=pd.read_sql_query("""select distinct t.chembl_id,s.accession
   from target_dictionary t join target_components c on t.tid=c.tid
   join component_sequences s on s.component_id=c.component_id order by t.chembl_id,s.accession""",db)
  targets=targets[targets.chembl_id.isin(ids)]
  assert set(targets.chembl_id)==ids and not targets.accession.isna().any()
  targets.to_csv(out/'prior_accessions.csv',index=False)
  print(len(targets),'mapped',targets.accession.nunique(),flush=True)
  n=0
  with (out/'chembl.blocks').open('wt',encoding='ascii') as f:
   for (k,) in db.execute("select standard_inchi_key from compound_structures where standard_inchi_key is not null"):
    f.write(k[:14]+'\n');n+=1
  print(n,'ChEMBL compound keys',flush=True)
def work(inp,prev,out):
 out.mkdir(exist_ok=True)
 if inp.name.endswith('.tar.gz'):
  with tempfile.TemporaryDirectory(dir=out) as tmp:
   db=Path(tmp)/'source.db'
   with tarfile.open(inp,'r|gz',bufsize=1024*1024) as tf:
    for m in tf:
     if m.isfile() and m.name.endswith('chembl_37.db'):
      print('Reading official database',m.size,flush=True)
      with db.open('wb') as fh, tf.extractfile(m) as src:
       shutil.copyfileobj(src,fh,1024*1024*8)
      assert db.stat().st_size==m.size
      break
   rebuild(db,prev,out)
 else:rebuild(inp,prev,out)
 with inp.open('rb') as f:(out/'ChEMBL37.sha256').write_text(hashlib.file_digest(f,'sha256').hexdigest()+'  '+inp.name+'\n')
if __name__=='__main__':work(Path(sys.argv[1]),Path(sys.argv[2]),base/'intermediate')