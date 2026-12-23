"""Sequence identity sensitivity for an assay-independent, fixed target comparison."""
from pathlib import Path
import csv, json, hashlib,os,sys,time,collections
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from biotite.sequence import ProteinSequence
from biotite.sequence.align import align_optimal,SubstitutionMatrix
import biotite
from concurrent.futures import ProcessPoolExecutor
B=Path(__file__).resolve().parent
access=B.parent/'features/accessions.csv'
panels=B.parent/'validation/panels.csv'
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
seqs={r['accession']:ProteinSequence(r['sequence']) for r in read(access)}
mat=SubstitutionMatrix.std_protein_matrix()
def compute(x):
    a,b=x
    p=seqs[a];q=seqs[b]
    z=align_optimal(p,q,mat,gap_penalty=(-11,-1),local=True,max_number=1)[0]
    v=z.trace
    idx=v[(v[:,0]>=0)&(v[:,1]>=0)]
    ident=int((p.code[idx[:,0]]==q.code[idx[:,1]]).sum())
    aligned=len(idx)
    total=len(v)
    identity=ident/aligned if aligned else 0.
    coverage=aligned/max(len(p),len(q))
    yes=int(10*ident>=3*aligned and 10*aligned>=7*max(len(p),len(q)))
    return [a,b,identity,coverage,yes,len(p),len(q),aligned,ident,total,aligned/len(p),aligned/len(q),z.score,ident/total if total else 0.,int(10*ident>=3*total and 10*aligned>=7*max(len(p),len(q)))]
def write(path,headers,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        wr=csv.writer(f,lineterminator='\n');wr.writerow(headers);wr.writerows(rows)
def main(jobs):
    d=read(panels)
    ref=sorted({r['accession'] for r in d if r['series'] in {'initial','additional'} and int(r['eligible'])>0})
    sets={s:sorted({r['accession'] for r in d if r['series']==s and (s!='patent' or r['unseen']=='True')}) for s in ('patent','heldout','temporal')}
    assert ref and all(sets.values())
    pairs=sorted({(a,b) for test in sets.values() for a in test for b in ref if a!=b})
    pairs.sort(key=lambda pair:len(seqs[pair[0]])*len(seqs[pair[1]]),reverse=True)
    print('pairs',len(pairs),'queries',len(set(a for a,b in pairs)),flush=True)
    cols='accession1 accession2 identity coverage_long similar length1 length2 paired_positions identical_positions columns coverage1 coverage2 score identity_with_gaps similar_with_gaps'.split()
    t0=time.perf_counter();results=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,m in enumerate(pool.map(compute,pairs,chunksize=6),1):
            results.append(m)
            if i%3000==0:print(i,round(time.perf_counter()-t0,1),flush=True)
    results.sort()
    assert len(results)==len(pairs)
    write(B/'sequence_pairs.csv',cols,results)
    groups={a:[r for r in results if r[0]==a] for a in set(r[0] for r in results)}
    summary=[]
    for k,v in sets.items():
        for a in v:
            group=groups[a];assert len(group)==len(ref)-int(a in ref)
            hits=[r for r in group if r[4]]
            mx=max([r[2] for r in hits],default=None)
            best='|'.join(r[1] for r in hits if r[2]==mx)
            summary.append([k,a,len(group),len(hits),mx,best,sum(r[-1] for r in group)])
    write(B/'sequence_matches.csv','series accession references matches best_identity closest_accessions matches_with_gaps'.split(),summary)
    meta=dict(inputs={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (access,panels)},biotite=biotite.__version__,numpy=np.__version__,comparisons=len(results),matched_pairs=sum(r[4] for r in results),queries_by_set={k:len(v) for k,v in sets.items()},covered_by_set={k:sum(r[0]==k and r[3]>0 for r in summary) for k in sets},covered_including_gaps={k:sum(r[0]==k and r[6]>0 for r in summary) for k in sets})
    print(meta,flush=True);(B/'sequence_summary.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 8)

