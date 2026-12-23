"""Independent direct lookup of the selected reaction set IDs in the three original archives."""
from pathlib import Path
import zipfile,sys,pandas as pd,json,csv,io,hashlib
B=Path(__file__).resolve().parent
E=B/'evidence'
def main(src):
 s=pd.read_csv(E/'selected_rows.csv.gz',keep_default_na=False)
 m=pd.read_csv(E/'patent_structures.csv.gz',keep_default_na=False).set_index('mid')
 assert not s.empty and set(s.mid)==set(m.index)
 v={}; raw=[];need=set(s.rsid.astype(str))
 with zipfile.ZipFile(src/'BindingDB_rsid_eaids_202610_tsv.zip') as z,z.open('BindingDB_rsid_eaids.tsv') as f:
  next(f)
  for b in f:
   a,b=b.decode().strip().split('\t')
   if a in need:v[int(a)]=b
 want=set(v.values())
 with zipfile.ZipFile(src/'BindingDB_Assays_202610_tsv.zip') as z,z.open('BindingDB_Assays.tsv') as f:
  next(f)
  for b in f:
   a,r,n,k=b.decode(errors='replace').rstrip('\r\n').split('\t')
   if k.strip():want.discard(a+'_'+r)
 assert not want
 assert s.rsid.map(v).eq(s.eaid).all()
 print('All entry-assay mappings verified',flush=True)
 rel={};krows=[]
 for t in s.itertuples():rel.setdefault(str(t.rsid).encode('ascii'),[]).append(t)
 sk=m.key.to_dict();ss=m.smiles.to_dict();tg=m.target.to_dict()
 with zipfile.ZipFile(src/'BindingDB_All_202610_tsv.zip') as z,z.open('BindingDB_All.tsv') as f:
  next(f)
  for b in f:
   a=b.partition(b'\t')[0]
   if a not in rel:continue
   cc=[x.strip() for x in b.decode(errors='replace').split('\t',46)]
   for t in rel.pop(a):
    assert cc[16]=='US Patent' and cc[21]==t.raw_patent and cc[7]=='Homo sapiens' and cc[39]=='1'
    assert cc[44]==t.uniprot and cc[18]==t.entrydoi and cc[6]==tg[t.mid],(cc[44],t.uniprot,cc[18],t.entrydoi,cc[6],tg[t.mid],t.mid)
    assert int(cc[4])==t.mid and cc[3]==sk[t.mid] and cc[1]==ss[t.mid]
    assert abs(float(cc[8 if t.endpoint=='Ki' else 9])-t.nM)<1e-9
    if t.mid in [730884,730882,730857]:
     print(t.mid,t.rsid,cc[5],cc[8],flush=True)
     krows.append([t.mid,t.rsid,cc[5],cc[8]])
 assert not rel
 pd.DataFrame(krows,columns=['mid','rsid','ligand_name','Ki_nM']).to_csv(E/'case_lookup.csv',index=False)
 assert s.groupby('mid').nM.median().sub(m.nM).abs().max()<1e-9
 print('Selected potency rows and registration medians verified',len(s),len(m),flush=True)
 (E/'source_check.json').write_text(json.dumps(dict(reactant_set_endpoint_rows=len(s),unique_reactant_set_ids=int(s.rsid.nunique()),entry_assays=int(s.eaid.nunique()),monomer_medians=len(m),raw_value_matches=len(s),study='BindingDB US Patent',release='202610'),indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))