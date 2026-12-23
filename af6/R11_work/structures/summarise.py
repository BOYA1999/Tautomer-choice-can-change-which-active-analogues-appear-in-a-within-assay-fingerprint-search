"""Independent sequence checks, repeat structures and coordinate correspondence controls."""
from pathlib import Path
import argparse,json,gzip
import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
base=Path(__file__).resolve().parent
cli=argparse.ArgumentParser()
cli.add_argument('--src',type=Path,default=base)
cli.add_argument('--results',type=Path,default=base)
args=cli.parse_args()
src=args.src
out=args.results
def load(path):
 return pd.read_csv(path,dtype={'pdb':str,'pdb1':str,'pdb2':str,'chain':str,'chain1':str,'chain2':str})
def save(df,name):
 df.to_csv(out/(name+'.csv'),index=False,float_format='%.8g',lineterminator='\n')
t=load(src/'targets.csv').set_index('accession')
m=load(src/'representatives.csv')
a=load(src/'reference_sequences.csv').set_index('accession')
primary=m.query('priority==1').set_index('accession')
p,w,v,b=[load(out/(k+'.csv')) for k in ['pairs','within_accession','reversed_similar','alternate_pairs']]
for table in (p,w,v,b):
 assert table.error.isna().all()
 assert table[['tm_short','tm_long','coverage1','coverage2','coverage_long']].apply(lambda s:s.between(0,1).all()).all()
 assert (table.strict<=table.similar).all()
 assert np.allclose(table.coverage_long,table.aligned/table[['length1','length2']].max(axis=1))
assert len(p)==len(primary)*(len(primary)-1)//2 and (p.accession1<p.accession2).all()
assert set(zip(v.accession2,v.accession1))==set(zip(p.loc[p.similar.eq(1),'accession1'],p.loc[p.similar.eq(1),'accession2']))
raw=json.loads(gzip.decompress((src/'traces.json.gz').read_bytes()))
aligner=PairwiseAligner(mode='local',match_score=3,mismatch_score=-2,open_gap_score=-5,extend_gap_score=-.1)
audit=[];mapped={};residues=[]
for key,rows in raw.items():
 ref=a.loc[key[:-2],'sequence']; q=''.join(r[4] for r in rows)
 alignment=aligner.align(ref,q)[0]
 idx,jdx=alignment.indices
 pos={int(j):int(i) for i,j in zip(idx,jdx) if i>=0 and j>=0}
 same=sum(ref[i]==q[j] for j,i in pos.items())
 unchanged=sum(i+1==rows[j][2] for j,i in pos.items())
 mapped[key]={i:rows[j][5]['CA'] for j,i in pos.items()}
 audit.append(dict(trace=key,observed=len(q),reference_length=len(ref),mapped=len(pos),identical=same,
   identity_per_observed=same/len(q),positions_agree_with_struct_ref=unchanged,positions_disagree=len(pos)-unchanged))
 for j,r in enumerate(rows):
  residues.append([key,r[0],r[1],r[2],r[4],pos[j]+1 if j in pos else '',ref[pos[j]] if j in pos else ''])
audit=pd.DataFrame(audit)
save(audit,'residue_map_audit')
pd.DataFrame(residues,columns=['trace','label_seq','author_number','pdb_dbref_number','observed_aa','reference_position','reference_aa']).to_csv(out/'residue_map.csv.gz',index=False,lineterminator='\n',compression={'method':'gzip','mtime':0})
def kabsch_tm(x,y,L):
 x=x-x.mean(0); y=y-y.mean(0)
 u,s,v=np.linalg.svd(x.T@y)
 if np.linalg.det(u@v)<0:u[:,-1]*=-1
 d=np.linalg.norm(x@u@v-y,axis=-1)
 return np.sum(1/(1+(d/(1.24*np.cbrt(L-15)-1.8))**2))/L
controls=[]
for r in w.itertuples():
 acc=r.accession1
 x,y=mapped[acc+'_1'],mapped[acc+'_2']
 shared=sorted(set(x)&set(y)); L=max(r.length1,r.length2)
 rec=dict(accession=acc,observed_overlap=len(shared),fraction=len(shared)/L,similar=r.similar,tm_long=r.tm_long)
 if len(shared)/L>=.70:
  X=np.array([x[i] for i in shared]);Y=np.array([y[i] for i in shared])
  score=kabsch_tm(X,Y,L)
  shifts=np.unique(np.rint(np.linspace(len(shared)*.25,len(shared)*.75,50)).astype(int))
  sims=[kabsch_tm(X,np.roll(Y,n,axis=0),L) for n in shifts]
  rec.update(shared_tm=score,shift_count=len(shifts),median_shifted_tm=np.median(sims),max_shifted_tm=max(sims))
 controls.append(rec)
controls=pd.DataFrame(controls)
save(controls,'alignment_controls')
good=set(controls.query('fraction>=.70').accession)
alt=p.merge(b,on=['accession1','accession2'],suffixes=['','_alternate'],how='inner',validate='1:1')
def alt_stats(sub):
 return dict(n=len(sub),primary=int(sub.similar.sum()),alternate=int(sub.similar_alternate.sum()),
             both=int((sub.similar&sub.similar_alternate).sum()),jaccard=(sub.similar&sub.similar_alternate).sum()/(sub.similar|sub.similar_alternate).sum())
subs=alt.loc[alt.accession1.isin(good)&alt.accession2.isin(good)]
hits=p.query('similar==1')
neigh=[]
for r in hits.loc[hits.R10_count>0].itertuples():
 for focal,other in [(r.accession1,r.accession2),(r.accession2,r.accession1)]:
  if t.loc[focal,'R10']==0: continue
  x,y=primary.loc[focal],primary.loc[other]
  neigh.append(dict(focal=focal,focal_gene=a.loc[focal,'gene'],focal_pdb=x.pdb,focal_chain=x.chain,
   neighbor=other,neighbor_gene=a.loc[other,'gene'],neighbor_pdb=y.pdb,neighbor_chain=y.chain,
   neighbor_R9=y.R9_patent,neighbor_ChEMBL=y.ChEMBL,aligned=r.aligned,coverage_focal=r.aligned/x.observed,
   coverage_neighbor=r.aligned/y.observed,tm_long=r.tm_long,median_A=r.median_A,pairs_5A=r.pairs_5A,strict=r.strict))
neigh=pd.DataFrame(neigh).sort_values(['focal','tm_long'],ascending=[True,False])
save(neigh,'R10_structural_neighbors')
d=dict(targets=len(t),screened_cif=len(load(src/'screened_pdb.csv')),eligible_accessions=len(primary),represented=primary[['R9_patent','R10','ChEMBL']].sum().to_dict(),
 n_pairs=len(p),similar=int(p.similar.sum()),strict=int(p.strict.sum()),similar_different_pdb=int(hits.same_pdb.eq(0).sum()),
 traces=len(m),min_identity_per_observed=audit.identity_per_observed.min(),any_position_disagreement=int(audit.positions_disagree.gt(0).sum()),
 same_accession=len(w),same_accession_similar=int(w.similar.sum()),same_accession_overlap70=len(good),
 same_accession_overlap70_similar=int(controls.loc[controls.accession.isin(good),'similar'].sum()),
 median_tm_shared_positions=controls.shared_tm.median(),median_of_shift_medians=controls.median_shifted_tm.median(),
 maximum_after_shift=controls.max_shifted_tm.max(),shift_control_count=int(controls.shift_count.sum()),
 retained_reversing_hits=int(v.similar.sum()),alternate=alt_stats(alt),alternate_matched_regions=alt_stats(subs),
 R10_distinct_focals_with_neighbor=neigh.focal.nunique(),R10_neighbors=len(neigh),R10_neighbors_strict=int(neigh.strict.sum()),
 R10_R9_neighbors=int(neigh.neighbor_R9.sum()),R10_ChEMBL_neighbors=int(neigh.neighbor_ChEMBL.sum()))
print(json.dumps(d,indent=2))
(out/'summary.json').write_text(json.dumps(d,indent=2)+'\n',encoding='utf8')
