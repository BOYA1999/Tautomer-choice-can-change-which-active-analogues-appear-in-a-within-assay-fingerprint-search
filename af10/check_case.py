"""Check the chemical example and denominators against the study archives."""
from pathlib import Path
import argparse, json
from zipfile import ZipFile
import pandas as pd
import numpy as np
from rdkit import Chem,DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
b=Path(__file__).resolve().parent
args=argparse.ArgumentParser(description=__doc__)
args.add_argument("data", type=Path, help="Directory of Additional files 2 and 8")
args.add_argument("--output", type=Path, required=True)
opts=args.parse_args()
out=opts.output
out.mkdir(parents=True)
def read(n,f):
    with ZipFile(opts.data/f'Additional_file_{n}.zip') as z:
        return pd.read_csv(z.open(f),compression='gzip' if f.endswith('.gz') else None,low_memory=False)
f=GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def fp(s):
    m=Chem.MolFromSmiles(s)
    Chem.RemoveStereochemistry(m)
    return f.GetFingerprint(m)
t=read(2,'results/structures.csv')
g=t[(t.assay=='CHEMBL832268')&(t.reason=='kept')].copy()
q=g[g.compound=='CHEMBL184913'].iloc[0]
assert q.endpoint=='IC50' and g.compound.is_unique
v=[fp(s) for s in g.canonical]
a=read(2,'external/evidence/initial_rankings.csv.gz').query('query=="CHEMBL184913"').iloc[0]
scores={}
for k,c in [('P','parent'),('C','canonical')]:
    g[k+'_score']=DataStructs.BulkTanimotoSimilarity(fp(q[c]),v)
    self_value=g.loc[g.compound==q.compound,k+'_score'].iloc[0]
    assert (g[k+'_score']>=self_value).sum()==1
    scores['self_'+k]=float(self_value)
assert np.isclose(scores['self_P'],a.pc_self) and scores['self_C']==1
h=g[(g.source_block!=q.source_block)&(g.achiral!=q.achiral)].copy()
assert len(h)>=10
h['num']=h.compound.str[6:].astype(int)
h['active']=h.nM<=1000
h['tenfold']=h.nM<=q.nM/10
top={}
for k in ('P','C'):
    h=h.sort_values([k+'_score','num'],ascending=[False,True])
    h[k+'_rank']=range(1,len(h)+1)
    x=h.iloc[:10]
    top[k]=list(x.compound)
    assert top[k]==a[k+'_ids'].split('|')[:10]
    scores[k+'_cutoff']=float(x[k+'_score'].iloc[-1])
    scores[k+'_active_count']=int(x.active.sum())
    scores[k+'_best_nM']=float(x.nM.min())
    scores[k+'_tenfold_hits']=list(x[x.tenfold].compound)
    scores[k+'_IDs']=list(x.compound)
h['status']=np.select([(h.P_rank<=10)&(h.C_rank<=10),h.P_rank<=10,h.C_rank<=10],['shared','P only','C only'],default='neither')
h=h.sort_values('P_rank')[['compound','nM','active','tenfold','P_rank','C_rank','P_score','C_score','status','canonical']]
h.to_csv(out/'PDGFRb_all.csv',index=False)
h[h.status!='neither'].to_csv(out/'PDGFRb_union.csv',index=False)
(out/'case.json').write_text(json.dumps(scores,indent=2)+'\n')
ref=read(2,'results/paired_intervals.csv').query('clustering=="assay" and metric=="top10_active_changed"').set_index('cohort')
pat=read(8,'resolution/query_intervals.csv').query('scope=="all_panels" and rule=="all" and outcome=="active_change_pct"').set_index('series')
edge=read(8,'edge/features.csv.gz').query('unique_first==1')
rows=[]
for series in ('initial','additional','patent','heldout','extension'):
    e=edge[edge.series==series]
    n=len(e)
    y=int(e.active_change.sum())
    if series in ('initial','additional'):
        z=ref.loc['initial' if series=='initial' else 'repeat']
        assert (z.n,z.total)==(n,y)
        lo,hi=100*z.lo,100*z.hi
        ci_source='Additional file 2, results/paired_intervals.csv'
    elif series in ('patent','heldout'):
        z=pat.loc[series]
        assert z.queries==n and np.isclose(z.estimate,100*y/n)
        lo,hi=z.lo,z.hi
        ci_source='Additional file 8, resolution/query_intervals.csv'
    else:
        u=e.groupby('assay').active_change.agg(['sum','size'])
        m=len(u)
        w=np.random.default_rng(20261214).multinomial(m,np.full(m,1/m),size=10000)
        lo,hi=np.percentile(100*(w @ u['sum'])/(w @ u['size']),[2.5,97.5])
        ci_source='Additional file 8, edge/features.csv.gz. Exploratory 10000 panel bootstrap draws with seed 20261214'
    rows.append(dict(series=series,unique_first=n,panels=e.assay.nunique(),active_changes=y,percent=100*y/n,
                     low_percent=lo,high_percent=hi,affected_panels=e[e.active_change==1].assay.nunique(),
                     tenfold_switches=e.switch.sum(),informative=((e.available==1)&(e.fp_changed==1)).sum(),interval_source=ci_source))
s=pd.DataFrame(rows)
s.to_csv(out/'cohort_results.csv',index=False)
p=read(8,'policy/lists.csv.gz').query('series=="patent" and eligible==1')
cohorts=read(8,'transfer/cohorts.csv.gz')
novel=cohorts.loc[(cohorts.series=='patent') & (cohorts.novel==1) & (cohorts.eligible==1),['series','assay','query']]
adapt=p.merge(novel,on=['series','assay','query'],how='inner',validate='many_to_one')
print(s.iloc[:,:10].round(3).to_string(index=False))

assert not novel.duplicated().any() and len(adapt)==2*len(novel)
exchange=[]
for label, subset, rule in [('fixed',p,'hybrid'), ('adaptive_novel',adapt,'adaptive')]:
    delta=subset[rule]-subset['base']
    exchange.append(dict(policy=label,lists=len(delta),rescued=int((delta>0).sum()),
                         new_misses=int((delta<0).sum()),net=int(delta.sum())))
pd.DataFrame(exchange).to_csv(out/'policy_checks.csv',index=False)
