"""Collect Swiss-Prot names and sequences and PDB annotations from BindingDB 202612."""
from pathlib import Path
import os,gzip,zipfile,csv,re,sys,collections
here=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def source(root):
    ev=Path(os.getenv('AF2',root.parent/'af2'))/'external/evidence'
    if not (ev/'panel_descriptors.csv').exists() or not (root/'R10_work/output/panel_descriptors.csv').exists():
        req=read(here/'requests.csv')
        return tuple({r['accession']:r[k] for r in req if r[k]} for k in ('r9_patent','chembl_target','r10_patent'))
    p={r['uniprot']:r['panel'] for r in read(ev/'panel_descriptors.csv')}
    c={r['accession']:r['chembl_id'] for r in read(ev/'prior_accessions.csv')}
    d={r['uniprot']:r['panel'] for r in read(root/'R10_work/output/panel_descriptors.csv')}
    return p,c,d
def collect(src,accessions,out):
    ids={k.encode() for k in accessions}
    seq=collections.Counter()
    with zipfile.ZipFile(src) as z,z.open(z.namelist()[0]) as fh:
        h=fh.readline().decode().rstrip().split('\t')
        assert h[40]=='BindingDB Target Chain Sequence 1' and h[44].startswith('UniProt (SwissProt) Primary ID')
        for b in fh:
            c=b.split(b'\t',45)
            if len(c)<45 or c[39]!=b'1' or c[44] not in ids or c[7].strip()!=b'Homo sapiens':continue
            seq[tuple(c[i].strip().decode('utf8',errors='replace') for i in (44,43,42,40,41))]+=1
    with out.open('w',encoding='utf8',newline='') as fh:
        wr=csv.writer(fh,lineterminator='\n')
        wr.writerow(['accession','entry','swiss_name','sequence','pdb','count'])
        for k,n in sorted(seq.items()):wr.writerow([*k,n])
    print(len(seq),'rows',len(set(k[0] for k in seq)),'accessions')
if __name__=='__main__':
    root=here.parent.parent
    f=Path(sys.argv[1]) if len(sys.argv)>1 else root/'data/BindingDB_202612/BindingDB_Patents_202612_tsv.zip'
    collect(f,{'Q96QP1'},here/'bindingdb_names.csv')

