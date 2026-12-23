"""Stream the three October 2026 BindingDB TSV archives. Preserve original row IDs."""
from pathlib import Path
import csv,sys,zipfile,gzip,json,hashlib
from collections import Counter
base=Path(__file__).resolve().parent
dest=base/'intermediate'
dest.mkdir(exist_ok=True)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(source_dir):
 profiles={}
 for part in ['rsid_eaids','Assays','All']:
  p=source_dir/f'BindingDB_{part}_202610_tsv.zip'
  profiles[p.name]={'sha256':digest(p),'bytes':p.stat().st_size}
  with zipfile.ZipFile(p) as z,z.open(f'BindingDB_{part}.tsv') as f:
   h=f.readline().decode('utf-8').strip().split('\t')
   if part=='All':
    assert h[0]=='BindingDB Reactant_set_id' and h[16]=='Curation/DataSource' and h[21]=='Patent Number' and h[44].startswith('UniProt (SwissProt) Primary')
    source=Counter()
    total=0
    with gzip.open(dest/'patent.tsv.gz','wt',encoding='utf-8',compresslevel=1,newline='') as out:
     wr=csv.writer(out,delimiter='\t',lineterminator='\n')
     wr.writerow('rsid smiles key mid target species Ki IC50 source doi entrydoi patent pubdate entrydate org chains reviewed uniprot'.split())
     for b in f:
      total+=1
      if total%500000==0:print('Rows scanned',total,flush=True)
      c=b.split(b'\t',45)
      if len(c)<45:source['short']+=1;continue
      src=c[16].strip().decode(errors='replace')
      source[src]+=1
      if not c[21].strip() or c[39].strip()!=b'1' or c[7].strip()!=b'Homo sapiens' or not c[44].strip():continue
      if not (c[8].strip() or c[9].strip()):continue
      wr.writerow([c[i].strip().decode(errors='replace') for i in [0,1,3,4,6,7,8,9,16,17,18,21,23,24,25,39,43,44]])
    print(total,source,flush=True);profiles[p.name].update({'source_counts':dict(source),'rows':total})
   else:
    with (dest/f'{part}.tsv').open('wb') as out:
     out.write(('\t'.join(h)+'\n').encode())
     for b in f:out.write(b)
 (dest/'archive_sources.json').write_text(json.dumps(profiles,indent=2),encoding='utf-8')
if __name__=='__main__':run(Path(sys.argv[1]))