"""Read December release and compare with October. No retrieval results needed."""
from pathlib import Path
import os,hashlib,zipfile,re,gzip,csv,json,shutil
from collections import Counter
from functools import lru_cache
B=Path(__file__).resolve().parents[1]
I=B/'intermediate';O=B/'output'
for p in (I,O):p.mkdir(exist_ok=True)
root=B.parent
src=Path(os.environ.get('DEC',root/'data/BindingDB_202612'))
october=Path(os.environ.get('OCT',root/'data/BindingDB_202610'))
prev=Path(os.environ.get('AF2',root.parent/'af2'))
old=Path(os.environ.get('OCT_INDEX',prev/'external/intermediate'))
ev=prev/'external/evidence'
@lru_cache(None)
def norm(s):
 m=re.fullmatch(r'US(\d{7,11})(?:[AB]\d)?',re.sub(r'[-,\s]','',str(s).upper()))
 return 'US'+str(int(m[1])) if m else ''
def dump(d,p):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,default=int),encoding='utf8')
def readsource():
 d={};sums=json.loads((ev/'archive_sources.json').read_text())
 for label,base,version,part in [('pat',src,'202612','Patents'),('a',src,'202612','Assays'),('m',src,'202612','rsid_eaids'),('old',october,'202610','All'),('oma',october,'202610','rsid_eaids'),('oa',october,'202610','Assays')]:
  f=base/('BindingDB_'+part+'_'+version+'_tsv.zip')
  with f.open('rb') as file:h=hashlib.file_digest(file,'sha256').hexdigest()
  with f.open('rb') as file:md=hashlib.file_digest(file,'md5').hexdigest()
  if version=='202610':assert h==sums[f.name]['sha256']
  else:assert md=={'pat':'8fe491aa32baa9bca9afb824361f50e6','a':'3712207683b6dff170d76594886a1f04','m':'779311a715d1f3b67086f8ac9ad770cc'}[label]
  d[f.name]=dict(size=f.stat().st_size,sha256=h,md5=md)
  print('verified',f.name,flush=True)
  if part in ('rsid_eaids','Assays'):
   with zipfile.ZipFile(f) as z,z.open(z.namelist()[0]) as g,(I/f'{part}_{version}.tsv').open('wb') as w:shutil.copyfileobj(g,w)
  else:
   docs=set();entries=set();n=0;ct=Counter()
   with zipfile.ZipFile(f) as z,z.open(z.namelist()[0]) as g,gzip.open(I/(label+'.tsv.gz'),'wt',encoding='utf8',newline='',compresslevel=1) as w:
    h=g.readline().decode().strip().split('\t')
    assert h[0]=='BindingDB Reactant_set_id' and h[16]=='Curation/DataSource' and h[21]=='Patent Number' and h[44].startswith('UniProt (SwissProt) Primary')
    wr=csv.writer(w,delimiter='\t',lineterminator='\n')
    wr.writerow('rsid smiles key mid target species Ki IC50 source doi entrydoi patent pubdate entrydate org chains reviewed uniprot'.split())
    for b in g:
     n+=1
     c=b.split(b'\t',45 if label=='pat' else 22)
     if len(c)<22:ct['short']+=1;continue
     ct[c[16].strip().decode(errors='replace')]+=1
     if c[21].strip():docs.add(norm(c[21].strip().decode(errors='replace')))
     if label=='old' or len(c)<45:continue
     if c[18].strip():entries.add(c[18].strip().decode(errors='replace'))
     if not c[21].strip() or c[39].strip()!=b'1' or c[7].strip()!=b'Homo sapiens' or not c[44].strip() or not (c[8].strip() or c[9].strip()):continue
     wr.writerow([c[j].strip().decode(errors='replace') for j in [0,1,3,4,6,7,8,9,16,17,18,21,23,24,25,39,43,44]])
    docs.discard('')
    (I/(label+'_patents.txt')).write_text('\n'.join(sorted(docs)))
    d[f.name].update(rows=n,counts=dict(ct),unique_norm_us=len(docs))
    print(label,n,ct,len(docs),flush=True)
 dump(d,O/'input_checksums.json')
if __name__=='__main__':readsource()
