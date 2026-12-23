"""Audit normalised publication numbers, accessions and connectivity against an independent full-release read."""
from pathlib import Path
import pandas as pd,sys,re,sqlite3,json
from contextlib import closing
B=Path(__file__).resolve().parent
E=B/'evidence'
s=pd.read_csv(E/'patent_structures.csv.gz')
nums={str(int(a[2:])) for a in s.patent}
blocks=set(s.source_block)|set(s.p_key.str[:14])|set(s.c_key.str[:14])
with closing(sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
 us={str(int(re.search(r'\d+',p).group())) for p, in db.execute("select distinct patent_id from docs where patent_id like 'US%'")}
 assert not nums&us
 cur=db.execute("select standard_inchi_key from compound_structures where standard_inchi_key is not null")
 count=0
 overlap=set()
 for k, in cur:
  if k[:14] in blocks:overlap.add(k[:14])
  count+=1
 assert count>0 and not overlap
prev=pd.concat([pd.read_csv(p/'structures.csv').query('reason=="kept"') for p in [Path(sys.argv[2]),Path(sys.argv[2])/'repeat']])
old=set(prev.source_block)|set(prev.p_key.str[:14])|set(prev.c_key.str[:14])
assert not old&blocks and not set(s.achiral)&set(prev.achiral)
u=set(pd.read_csv(E/'prior_accessions.csv').accession)
assert s.uniprot.notna().all()
out={'ChEMBL37_structure_keys':count,'ChEMBL37_US_numbers':len(us),'BindingDB_US_numbers':len(nums),'patent_number_intersections':len(nums&us),'BindingDB_source_or_prepared_blocks':len(blocks),'connectivity_intersections':len(overlap),'prior_panel_achiral_intersections':len(set(s.achiral)&set(prev.achiral)),'prior_panel_footprint_intersections':len(old&blocks),'shared_accessions':len(set(s.uniprot)&u),'new_accessions':len(set(s.uniprot)-u)}
(E/'overlap_check.json').write_text(json.dumps(out,indent=2))
print(out)