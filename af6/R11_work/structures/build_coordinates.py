"""Select chains against frozen target IDs from PDB mmCIF. Rebuild directly from source CIF or use distributed coordinate traces."""
import argparse,hashlib,gzip,json,os,re,sys
from collections import defaultdict,Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import gemmi
base=Path(__file__).resolve().parent
def data_rows(file,targets,only=None):
 p=Path(file);block=gemmi.cif.read_file(str(p)).sole_block()
 pdb=gemmi.cif.as_string(block.find_value('_entry.id')).upper()
 assert p.stem.upper()==pdb
 name=gemmi.cif.as_string(block.find_value('_struct.title')).strip().replace('\n',' ')
 meth=gemmi.cif.as_string(block.find_value('_exptl.method') or '')
 if meth=='X-RAY DIFFRACTION':field='_refine.ls_d_res_high'
 elif meth=='ELECTRON MICROSCOPY':field='_em_3d_reconstruction.resolution'
 else:return []
 vals=[float(t) for t in block.find_values(field) if t not in ('.','?')]
 if not vals:return []
 res=max(vals)
 if not 0<res<=3.5:return []
 ref={x[0] for x in block.find('_struct_ref.',['id','db_name']) if x[1]=='UNP'}
 seg=[]
 for x in block.find('_struct_ref_seq.',['ref_id','pdbx_strand_id','pdbx_db_accession','seq_align_beg','seq_align_end','db_align_beg','db_align_end']):
  if x[0] not in ref or x[2] not in targets or not all(v.isdigit() for v in list(x)[3:]):continue
  start,end,u1,u2=map(int,list(x)[3:])
  if end-start!=u2-u1 or end-start+1<100: continue
  seg.append((x[2],x[1],start,end,u1,u2))
 if not seg:return []
 structure=gemmi.make_structure_from_block(block)
 rows=[]
 for acc,ch,start,end,u1,u2 in seg:
  if only and (acc,ch,start,end) not in only:continue
  residues=[];seen=set()
  if not structure[0].find_chain(ch):continue
  for r in structure[0][ch]:
   pos=r.label_seq
   if pos is None or not(start<=pos<=end) or pos in seen or r.entity_type!=gemmi.EntityType.Polymer:continue
   aa=gemmi.find_tabulated_residue(r.name)
   if not aa.is_amino_acid():continue
   if not aa.is_standard() and r.name!='MSE':continue
   xyz={}
   best={}
   for atom in r:
    k=atom.name
    if k not in ('N','CA','C','O','CB') or atom.occ<=0: continue
    if k in xyz and best[k]>=atom.occ:continue
    xyz[k]=[atom.pos.x,atom.pos.y,atom.pos.z]
    best[k]=atom.occ
   if not set(('N','CA','C','O')).issubset(xyz): continue
   seen.add(pos)
   residues.append([pos,str(r.seqid),u1+pos-start,'MET' if r.name=='MSE' else r.name,aa.one_letter_code.upper(),xyz])
  residues.sort(key=lambda r:r[0])
  if len(residues)<100 or len(residues)/(end-start+1)<.75:continue
  row=dict(accession=acc,pdb=pdb,chain=ch,start=start,end=end,unp_begin=u1,unp_end=u2,observed=len(residues),mapped_length=end-start+1,fraction=len(residues)/(end-start+1),resolution=res,method=meth,title=name)
  if only:row['coordinates']=residues;row['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
  rows.append(row)
 return rows
def scan(args):
 return data_rows(*args)
def main(args):
 out=args.out;out.mkdir(exist_ok=True,parents=True)
 t=pd.read_csv(args.targets);targets=set(t.accession)
 scope=set(pd.read_csv(args.screened,dtype={'pdb':str}).pdb)
 files={p.stem.upper():str(p) for p in args.cif_dir.rglob('*') if p.suffix.lower()=='.cif' and p.stem.upper() in scope}
 if not args.from_manifest:assert set(files)==scope, 'One or more screened mmCIF files missing'
 if args.from_manifest:
  selected=pd.read_csv(args.from_manifest,dtype={'chain':str,'pdb':str})
  assert set(selected.pdb)<=set(files)
 else:
  rows=[]
  with ProcessPoolExecutor(max_workers=args.workers) as workers:
   for batch in workers.map(scan,((file,targets) for file in files.values()),chunksize=12):rows.extend(batch)
  c=pd.DataFrame(rows).sort_values(['accession','observed','resolution','pdb','chain','start'],ascending=[True,False,True,True,True,True])
  c.to_csv(out/'eligible_segments.csv',index=False,lineterminator='\n')
  selected=c.drop_duplicates(['accession','pdb']).groupby('accession').head(2).copy()
  selected['priority']=selected.groupby('accession').cumcount()+1
  selected=selected.merge(t,on='accession',how='left',validate='many_to_one')
 coords={};checks=[]
 for r in selected.itertuples():
  seg=data_rows(files[r.pdb],targets,{(r.accession,r.chain,r.start,r.end)})
  assert len(seg)==1 and seg[0]['observed']==r.observed
  coords[f'{r.accession}_{r.priority}']=seg[0]['coordinates']
  checks.append(seg[0]['sha256'])
 selected['sha256']=checks
 selected.to_csv(out/'representatives.csv',index=False,lineterminator='\n')
 with (out/'traces.json.gz').open('wb') as data:data.write(gzip.compress(json.dumps(coords,separators=(',',':')).encode('utf8'),mtime=0))
 print('PDB files scanned',len(files),'selected entries',len(selected),'accessions',selected.accession.nunique())
 print(selected.groupby('priority')[['R9_patent','R10','ChEMBL']].sum())
 print(selected[selected.R10.eq(1)][['accession','pdb','chain','observed','resolution','unp_begin','unp_end']].to_string(index=False))
if __name__=='__main__':
 cli=argparse.ArgumentParser()
 cli.add_argument('--targets',type=Path,default=base/'targets.csv')
 cli.add_argument('--screened',type=Path,default=base/'screened_pdb.csv')
 cli.add_argument('--cif-dir',type=Path,required=True)
 cli.add_argument('--from-manifest',type=Path)
 cli.add_argument('--out',type=Path,default=base)
 cli.add_argument('--workers',type=int,default=6)
 main(cli.parse_args())
