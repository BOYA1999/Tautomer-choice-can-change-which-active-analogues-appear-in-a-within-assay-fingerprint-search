"""Compare original archive identifiers in addition to release-specific linkage files."""
from extract import *
def registry():
 docs=set();dois=set()
 for ver,fn in [('202610',october/'BindingDB_All_202610_tsv.zip'),('202612',src/'BindingDB_Patents_202612_tsv.zip')]:
  counts=Counter();ct=Counter()
  with zipfile.ZipFile(fn) as z,z.open(z.namelist()[0]) as file:
   file.readline()
   for line in file:
    c=line.split(b'\t',22)
    rsid=int(c[0])
    counts[rsid]+=1
    if ver=='202610':
     if c[18].strip():dois.add(c[18].strip().decode(errors='replace').lower())
    else:
     doc=norm(c[21].decode(errors='replace'))
     if doc:docs.add(doc)
     if rsid not in seen:ct['new_to_all']+=1
     if doc and doc not in octdocs:
      ct['new_document_rows']+=1
      if rsid not in seen:ct['new_document_new_rsid']+=1
  if ver=='202610':
   seen=set(counts);octdocs=set((I/'old_patents.txt').read_text().split())
   (I/'oct_dois.txt').write_text('\n'.join(sorted(dois)),encoding='utf8')
   (I/'oct_ids.txt').write_text('\n'.join(map(str,sorted(seen))))
  else:
   (I/'nonunique_rsid.txt').write_text('\n'.join(str(x) for x,n in counts.items() if n>1))
   d=dict(rows=sum(counts.values()),unique_rsid=len(counts),duplicate_id=sum(n>1 for n in counts.values()),duplicate_rows=sum(n for n in counts.values() if n>1),new_normalized_US_docs=len(docs-octdocs),**dict(ct))
   print(d);dump(d,O/'registry.json')
if __name__=='__main__':registry()
