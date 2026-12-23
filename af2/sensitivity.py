"""Exploratory eligibility, threshold and panel analyses for the supplement.
Run from the archive root as python sensitivity.py. No network access is needed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import io, lzma, zipfile, hashlib, json, sys
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parent
B = ROOT/'results'
E = ROOT/'external/evidence'
OUT = ROOT/'sensitivity'
OUT.mkdir(exist_ok=True)
RDLogger.DisableLog('rdApp.*')
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
def fp(s):
    return gen.GetFingerprint(Chem.MolFromSmiles(s))

def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False, float_format='%.12g')

def controls():
    with zipfile.ZipFile(ROOT/'inputs/benchmark.zip') as z:
        c = pd.read_csv(z.open('results/paired_neighbours.csv')).query('scheme=="ecfp4"').set_index("lib_pos")
        sc = np.load(io.BytesIO(z.read("data/scaffold_ids.npy")))
        thresholds = json.loads(z.read('results/neighbour_thresholds.json'))['thresholds_in_unique_first_subgroup']
    save(thresholds,'index_coverage')
    d = pd.read_csv(B/'controlled_checks.csv').query('B_unique_both').copy()
    assert len(d)==d.lib_pos.nunique()>0
    d['scaffold']=sc[d.lib_pos]
    g=d.groupby('scaffold').B_replaced.agg(['sum','size'])
    rng=np.random.default_rng(20261214)
    boot=[]
    for _ in range(20):
        j=rng.integers(0,len(g),(500,len(g)))
        boot.extend(g['sum'].to_numpy()[j].sum(1)/g['size'].to_numpy()[j].sum(1))
    lo,hi=np.quantile(boot,[.025,.975])
    save([dict(n=len(d),scaffolds=len(g),mean=d.B_replaced.mean(),lo=lo,hi=hi)],'scaffold_interval')
    rows=[]
    for label, group in [('all',d),('same',d[d.first_block_same==1]),('different',d[d.first_block_same==0])]:
        m = group[~group.C_fp_equal_canonical]
        assert not group.loc[group.C_fp_equal_canonical,'C_replaced'].any()
        rows.append(dict(first_block=label,n=len(group),raw=group.B_replaced.sum(),
            mismatch=len(m),replacements=m.C_replaced.sum(),conditional_mean=m.C_replaced.mean()))
    save(rows,'fingerprint_agreement')
    with np.load(ROOT/'inputs/atom_order.npz') as bits:
        save([dict(fingerprint=f,n=len(bits[f]),different=np.any(bits[f]!=0,axis=1).sum()) for f in bits.files],'atom_order')
    with np.load(ROOT/'inputs/variants.npz') as d:
        pos = d['ids']
        raw = {k:np.unpackbits(d[k],axis=1).astype(np.float32) for k in ('charge','salt','tautomer','shuffle')}
    lib=np.frombuffer(lzma.decompress((ROOT/'inputs/index.xz').read_bytes()),dtype=np.uint8).reshape(100000,256)
    library=np.unpackbits(lib,axis=1).astype(np.float32)
    assert np.array_equal(raw['shuffle'],library[pos])
    norms=library.sum(1)
    g=c.loc[pos]
    common=(g.canonical_worst==1).to_numpy()
    base=g.canonical_top10.map(lambda x:set(map(int,x.split('|')))).to_list()
    turnover={}
    for k in ('tautomer','charge','salt'):
        lists,unique=first10(raw[k],library,norms,pos)
        common &= unique
        diff=np.array([10-len(x&y) for x,y in zip(base,lists)])
        if k=='tautomer':
            assert np.all(diff==g.replaced) and np.all(unique==(g.raw_worst==1))
        turnover[k]=diff
    turnover['shuffle']=np.zeros(len(pos),dtype=int)
    save(dict(lib_pos=pos,unique_all=common,**turnover),'common_inputs')
    rows=[]
    for tag,mask in [('eligible',np.ones(len(g),dtype=bool)),('unique',common)]:
        for k,diffs in turnover.items():
            rows.append(dict(group=tag,edit=k,n=mask.sum(),total=diffs[mask].sum(),mean=diffs[mask].mean()))
    save(rows,'common_summary')
    assert len(pos)==len(common)>0 and common.any()
    print('Controlled and scaffold checks passed.')

def first10(queries, library, norms, pos):
    """Keep the benchmark's 20,000-row partitions and tie resolution."""
    full, unique = [], []
    for off in range(0,len(queries),250):
        q = queries[off:off+250]
        ix = pos[off:off+250]
        n = q.sum(1)
        rows = np.arange(len(q))
        top = np.full((len(q),10),-1.,dtype="f")
        idx = np.full((len(q),10),-1,dtype="i")
        hits = (q*library[ix]).sum(1)
        self_sim = hits/(norms[ix]+n-hits)
        count = np.zeros(len(q),dtype=int)
        for j in range(0,len(library),20000):
            overlap = q @ library[j:j+20000].T
            sim = overlap/(n[:,None]+norms[None,j:j+20000]-overlap)
            local = (ix>=j)&(ix<j+20000)
            sim[rows[local],ix[local]-j] = -1
            count += (sim >= self_sim[:,None]).sum(1)
            ids = np.argpartition(-sim,9,axis=1)[:,:10]
            both = np.hstack([top,np.take_along_axis(sim,ids,1)])
            order = np.argsort(-both,axis=1)[:,:10]
            top = np.take_along_axis(both,order,1)
            idx = np.take_along_axis(np.hstack([idx,ids+j]),order,1)
        full.extend(map(set,idx))
        unique.extend(count==0)
    return full,np.array(unique)


def panel_boot(r,rng):
    draws=[]
    for _,group in r.groupby('set'):
        a=group.groupby('assay')[['n','active_change','fp_changed']].sum().to_numpy()
        count=len(a)
        draws.append(rng.multinomial(count,np.full(count,1/count),size=10000)@a)
    total=np.sum(draws,axis=0)
    return 100*total[:,1:]/total[:,[0]]

def candidate_tests(name,r,s):
    # ID-based ties are stable after sorting numerically. Activity is used after ranking.
    s=s.copy()
    s['num']=s.compound.str[6:].astype(int)
    groups={a:g for a,g in s.sort_values('num').groupby('assay')}
    rows=[]
    for assay,block in r.groupby('assay'):
        g=groups[assay].reset_index(drop=True)
        ids,keys,ach=g.compound.values,g.source_block.values,g.achiral.values
        v=g.nM.values
        active=v<=1000
        lib=[fp(x) for x in g.canonical]
        for row in block.itertuples():
            i=np.flatnonzero(ids==row.query)[0]
            elig=np.flatnonzero((keys!=keys[i])&(ach!=ach[i]))
            def order(query):
                sim=np.asarray(DataStructs.BulkTanimotoSimilarity(query,lib))
                idx=elig[np.argsort(-sim[elig],kind='stable')][:50]
                return idx,sim[idx]
            c,cs=order(lib[i])
            p,ps=order(fp(g.parent[i])) if row.fp_changed else (c,cs)
            for rank,stored in ((p,row.P_ids),(c,row.C_ids)):
                assert list(ids[rank[:10]])==stored.split('|')[:10]
            changed=lambda a,b:int(set(a[active[a]])!=set(b[active[b]]))
            tenfold=lambda a:int(np.any(10*v[a]<=v[i]+1e-10))
            out={'panel':assay,'query':row.query}
            for k in (5,10,20,50):
                if len(elig)>=k:
                    out['k'+str(k)]=changed(c[:k],p[:k])
                    out['net'+str(k)]=tenfold(c[:k])-tenfold(p[:k])
            assert row.active_change==out['k10'] and row.better_C-row.better_P==out['net10']
            for pct in (40,50,60,70,80):
                cut=pct/100
                cm=c[:10][cs[:10]>=cut]
                pm=p[:10][ps[:10]>=cut]
                n=min(len(pm),len(cm))
                tag=str(pct)
                out['fixed'+tag]=changed(cm,pm)
                if row.unique_cp and row.unique_pp and min(row.pc_self,row.cp_self)>=cut:
                    out['active'+tag]=out['fixed'+tag]
                    out['filter'+tag]=tenfold(cm)-tenfold(pm)
                    out['equal'+tag]=tenfold(cm[:n])-tenfold(pm[:n])
                    out['both'+tag]=int(n>0)
                    out['empty'+tag]=int(len(pm)==0 and len(cm)==0)
            assert int('active50' in out)==row.common
            if row.common:
                assert out['filter50']==row.C_filter_matched-row.C_filter_other
                assert out['equal50']==row.C_equal_matched-row.C_equal_other
            rows.append(out)
    return pd.DataFrame(rows)

def panels():
    byk,bycut,cohort,strata,loo,conditional,boots=[],[],[],[],[],[],[]
    rng=np.random.default_rng(20261214)
    for name in ('initial','additional','patent'):
        t=pd.read_csv(E/(name+'_rankings.csv.gz'))
        r=t[t.unique_first==1].copy()
        if name=='patent':
            s=pd.read_csv(E/'patent_structures.csv.gz')
        else:
            folder=B if name=='initial' else B/'repeat'
            s=pd.read_csv(folder/'structures.csv').query('reason=="kept"').copy()
        r['n']=1
        assert not r.loc[r.fp_changed==0,'active_change'].any()
        if name!='patent':
            boots.append(panel_boot(r,rng))
        a=r.groupby('assay').active_change.agg(['sum','size'])
        a['pct']=100*a['sum']/a['size']
        a['loo']=100*(a['sum'].sum()-a['sum'])/(a['size'].sum()-a['size'])
        fr=s.groupby('assay').nM.apply(lambda x:(x<=1000).mean())
        sizes=s.groupby('assay').size()
        a['panel_size']=sizes
        a['active_fraction']=fr
        a['series']=name
        a['endpoint']=r.groupby('assay').endpoint.first()
        b=t[t.common==1].copy()
        b['equal']=b.C_equal_matched-b.C_equal_other
        b['cutoff']=b.C_filter_matched-b.C_filter_other
        b['nonempty']=(b.C_n_m>0)&(b.C_n_u>0)
        h=b.groupby('assay').cutoff.agg(['sum','size'])
        a['loo_cutoff']=100*(h['sum'].sum()-h['sum'])/(h['size'].sum()-h['size'])
        loo.append(a.reset_index())
        cohort.append(dict(series=name,n=len(r),fp_diff=r.fp_changed.sum(),changed=r.active_change.sum(),
            conditional_pct=100*r.active_change.sum()/r.fp_changed.sum(),panels=len(a),zero=(a['sum']==0).sum(),
            q1=a.pct.quantile(.25),median=a.pct.median(),q3=a.pct.quantile(.75),min_omit=a.loo.min(),
            max_omit=a.loo.max(),min_cutoff=a.loo_cutoff.min(),max_cutoff=a.loo_cutoff.max(),
            min_size=sizes.min(),max_size=sizes.max()))
        r['fraction_band']=pd.cut(r.assay.map(fr),[0,.5,.75,1])
        r['size_band']=pd.cut(r.assay.map(sizes),[0,59,99,199,499,100000])
        for key in ['set','endpoint','fraction_band','size_band']:
            for level,d in r.groupby(key,observed=True):
                strata.append(dict(series=name,factor=key,level=str(level),panels=d.assay.nunique(),
                   n=len(d),fp_diff=d.fp_changed.sum(),changed=d.active_change.sum(),rate=100*d.active_change.mean()))
        for typ,d in [('all',b),('both_nonempty',b[b.nonempty])]:
            conditional.append(dict(series=name,subset=typ,n=len(d),filter_net=d.cutoff.sum(),
                 filter_pp=100*d.cutoff.mean(),equal_net=d.equal.sum(),equal_pp=100*d.equal.mean()))
        res=candidate_tests(name,r,s)
        for k in ('5','10','20','50'):
            d=res.dropna(subset=['k'+k])
            byk.append(dict(series=name,k=k,n=len(d),changed=d['k'+k].sum(),pct=100*d['k'+k].mean(),
                matched_k10_change=d.k10.sum(),net_tenfold=d['net'+k].sum(),tenfold_pp=100*d['net'+k].mean()))
        for pct in ('40','50','60','70','80'):
            d=res.dropna(subset=['active'+pct])
            u=d[d['both'+pct]==1]
            bycut.append(dict(series=name,threshold=int(pct)/100,n=len(d),changed=d['active'+pct].sum(),
               pct=100*d['active'+pct].mean(),nonempty=len(u),changed_nonempty=u['active'+pct].sum(),
               double_empty=d['empty'+pct].sum(),filter_net=d['filter'+pct].sum(),
               filter_pp=100*d['filter'+pct].mean(),equal_net=d['equal'+pct].sum(),equal_pp=100*d['equal'+pct].mean(),
               fixed_n=len(res),fixed_changes=res['fixed'+pct].sum(),fixed_pct=100*res['fixed'+pct].mean()))
        print(name,'rankings verified',len(r),flush=True)
    limits=np.quantile(boots[0]-boots[1],[.025,.975],axis=0)
    save([dict(metric=m,lo=limits[0,i],hi=limits[1,i]) for i,m in enumerate(['active','fingerprint'])],'between_cohort')
    for arr,name in [(byk,'top_k'),(bycut,'thresholds'),(cohort,'series'),(strata,'strata'),
                       (pd.concat(loo),'panels'),(conditional,'nonempty')]:
        save(arr,name)

if __name__=='__main__':
    with threadpool_limits(limits=6):
        controls()
        panels()
