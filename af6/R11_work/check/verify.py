"""Independent list, overlap and target-matching checks for the test accessions."""
from pathlib import Path
import json, os, re, unicodedata
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE.parent
AF2=Path(os.getenv('AF2',R.parent.parent/'af2'))
AF4=Path(os.getenv('AF4',R.parent.parent/'af4'))
EXT=Path(os.getenv('EXT',R.parent/'R10_work'))
V=R/'validation'
F=R/'features'
E=AF2/'external/evidence'
panels=pd.read_csv(V/'panels.csv').set_index('assay')
old=panels.loc[panels.series.eq('patent')]
ch=panels[panels.series.isin(['initial','additional'])]
ref=ch[ch.eligible.gt(0)]
nov=old[~old.accession.isin(ch.accession)]
later=panels.loc[panels.series.eq('heldout')]
assert len(nov)==len(set(nov.accession))>0
assert nov.unseen.all() and len(ref)==len(set(ref.accession))>0
pat=pd.read_csv(E/'patent_structures.csv.gz')
pat=pat[pat.assay.isin(nov.index)]
assert set(pat.uniprot)==set(nov.accession) and pat.new_target.all()
chem=pd.concat(pd.read_csv(f/'structures.csv').query('reason=="kept"') for f in [AF2/'results',AF2/'results/repeat'])
assert set(chem.assay)==set(ch.index)
def blocks(d):
    vals=d[['source_block','p_key','c_key']].to_numpy().ravel()
    assert all(isinstance(v,str) and len(v)>=14 for v in vals)
    return {v[:14] for v in vals}
p,c=blocks(pat),blocks(chem)
stat=dict(patent_rows=len(pat),chembl_rows=len(chem),patent_connectivity=len(p),chembl_connectivity=len(c),
          shared_connectivity=len(p&c),shared_stereo_free_canonical=len(set(pat.achiral)&set(chem.achiral)),
          shared_accessions=len(set(nov.accession)&set(ch.accession)))
assert stat['shared_accessions']==stat['shared_connectivity']==stat['shared_stereo_free_canonical']==0

# Rebuild primary neighbours from registration lists and parent registration data.
rank=pd.read_csv(E/'patent_rankings.csv.gz')
rank=rank.loc[rank.assay.isin(nov.index)]
assert len(rank)==nov.active.sum() and not rank.duplicated(['query','assay']).any()
def validate_primary(assay,d):
    g=pat[pat.assay.eq(assay)].set_index('compound')
    row=nov.loc[assay]
    assert len(g)==row.registrations and int((~g.same_fp).sum())==row.fp_changed_pool
    assert set(d['query'])==set(g.index[g.nM<=1000])
    nm=g.nM.to_dict()
    key=g.source_block.to_dict()
    ach=g.achiral.to_dict()
    u=sw=change=diff_opp=opp=0
    for r in d.itertuples():
        qi=r.query
        pairs=[set(x.split('|')[:10]) for x in (r.P_ids,r.C_ids)]
        assert min(map(len,pairs))==max(map(len,pairs))==10
        assert all(ach[x]!=ach[qi] and key[x]!=key[qi] for x in set.union(*pairs))
        act=any(nm[x]<=1000 for x in set.symmetric_difference(*pairs))
        hits=[10*min(nm[x] for x in z)<=nm[qi]+1e-10 for z in pairs]
        available=any(10*nm[x]<=nm[qi]+1e-10 and ach[x]!=ach[qi] and key[x]!=key[qi] for x in nm)
        assert act==r.active_change and hits==[r.better_P,r.better_C] and r.available==available
        assert (hits[0]!=hits[1])==r.switch and r.fp_changed==int(not g.at[qi,'same_fp'])
        if r.unique_first==1:
            u+=1
            sw+=hits[0]!=hits[1]
            change+=act
            opp+=available
            diff_opp+=available and r.fp_changed
    assert (u,sw,change,opp,diff_opp)==(row.eligible,row.switches,row.changes,row.opportunities,row.diff_opportunity)
for a,d in rank.groupby('assay'): validate_primary(a,d)
stat['ecfp4_patent_lists']=2*len(rank)

# Recalculate tenfold outcomes for every available 10-neighbour list from saved indices.
checks=[]
methods=['ECFP4','ChemBERTa','MoLFormer']
for label,test,source,archive,structures in [
    ('novel',nov,AF4/'run','top10.npz',pat),('heldout',later,EXT/'metrics/run','top20.npz',pd.read_csv(EXT/'output/patent_structures.csv.gz'))]:
    qq=pd.read_csv(source/'queries.csv.gz')
    arr=np.load(source/archive)
    tops={m:arr[m][:,:,:10] for m in methods}
    q=qq[qq.assay.isin(test.index)]
    assert len(q)==test.model_covered.sum() and not q.duplicated(['assay','compound']).any()
    for a,d in q.groupby('assay'):
        g=structures[structures.assay.eq(a)].sort_values('mid')
        cols={k:g[k].to_numpy() for k in ['nM','achiral','source_block']}
        assert g.loc[g.nM<=1000,'compound'].tolist()==d.compound.tolist()
        row=np.flatnonzero(cols['nM']<=1000)
        eligible=(cols['achiral'][row,None]!=cols['achiral']) & (cols['source_block'][row,None]!=cols['source_block'])
        opportunity=eligible & (10*cols['nM']<=cols['nM'][row,None]+1e-10)
        assert np.array_equal(opportunity.any(1),d.available)
        use=opportunity.any(1)&d['diff'].eq(1).to_numpy()
        assert int(use.sum())==test.loc[a,'paired_models']
        for m in methods:
            idx=tops[m][d.index]
            numbers=np.arange(len(d))[:,None,None]
            assert eligible[numbers,idx].all() and (np.diff(np.sort(idx.astype(int),axis=2),axis=2)>0).all()
            found=opportunity[numbers,idx].any(axis=2)
            assert np.array_equal(found,d[[m+'_hitP',m+'_hitC']])
            assert found[use].sum()==test.loc[a,m+'_hits']
    stat[label+'_covered_active']=len(q)
    stat[label+'_covered_assays']=q.assay.nunique()
    stat[label+'_three_method_lists']=len(q)*len(methods)*2
    q=q[(q['diff']==1)&(q.available==1)]
    assert q.chem_loss.notna().all() and q.chem_collision.notna().all()
    for rule,x in [('all',q),('no_chem_collision',q[q.chem_collision.eq(0)]),('no_chem_query_loss',q[q.chem_loss.eq(0)]),
                   ('no_chem_panel_loss',q[q.chem_panel_loss.eq(0)]),('omit_flagged_assays',q[~q.assay.isin(test[test.flag].index)]),
                   ('all_three_unique',q[q.three_unique.eq(1)])]:
        out=dict(test=label,subset=rule,n_assays=x.assay.nunique(),queries=len(x),lists=2*len(x))
        for flag in ['chem_loss','chem_collision','mol_loss','mol_collision']:
            out[flag]=int(x[flag].sum())
        for m in methods:out[m+'_hits']=int(x[[m+'_hitP',m+'_hitC']].to_numpy().sum())
        for m in methods:
            per_query=x[[m+'_hitP',m+'_hitC']].mean(axis=1)
            out[m+'_macro_pct']=100*per_query.groupby(x.assay).mean().mean()
        checks.append(out)
pd.DataFrame(checks).to_csv(HERE/'token_checks.csv',index=False,float_format='%.9g')

# Reconstruct similarity matrices from raw per-domain and per-GO annotation tables.
tab=pd.read_csv(V/'matches.csv',keep_default_na=False).query('test=="novel"')
mat=pd.concat([ref,nov])
codes=list(mat.accession)
n=len(ref)
def jaccard(table,field):
    x=pd.crosstab(table.accession,table[field]).reindex(codes,fill_value=0).astype(bool).to_numpy(dtype=float)
    y=x[n:]@x[:n].T
    union=x[n:].sum(1)[:,None]+x[:n].sum(1)-y
    return y/np.maximum(union,1)
def name_score():
    trigrams=[]
    for x in mat.name:
        s=unicodedata.normalize('NFKD',x).lower()
        s=' '.join(w for w in re.split('[^a-z0-9]+',s) if w and not w.isdecimal())
        trigrams.append([s[i:i+3] for i in range(len(s)-2)])
    index={g:i for i,g in enumerate(sorted({z for words in trigrams for z in words}))}
    x=np.zeros((len(mat),len(index)))
    for i,words in enumerate(trigrams):
        for token in words:x[i,index[token]]+=1
    x/=np.maximum(1,np.linalg.norm(x,axis=1)[:,None])
    v=x[n:]@x[:n].T
    return np.where(v>=0.4-1e-12,v,0.)
def structure_score():
    d=pd.read_csv(R/'structures/pairs.csv')
    d=d[(d.tm_long>=.50)&(d.coverage_long>=.70)]
    matrix=pd.DataFrame(0.,index=nov.accession,columns=ref.accession)
    for row in d.itertuples():
        for a,b in [(row.accession1,row.accession2),(row.accession2,row.accession1)]:
            if a in matrix.index and b in matrix.columns:matrix.loc[a,b]=row.tm_long
    return matrix.to_numpy()
def sequence_score():
    d=pd.read_csv(R/'homology/sequence_pairs.csv')
    selected=(10*d.identical_positions>=3*d.paired_positions)&(10*d.paired_positions>=7*d[['length1','length2']].max(axis=1))
    assert np.array_equal(selected,d.similar)
    d=d[selected].copy()
    d['exact']=d.identical_positions/d.paired_positions
    return d.pivot(index='accession1',columns='accession2',values='exact').reindex(index=nov.accession,columns=ref.accession).fillna(0).to_numpy()
go=pd.read_csv(F/'go_annotations.csv')
go=go[(go.aspect=='F')&~go.go_id.isin(['GO:0003674','GO:0005488','GO:0005515'])]
cls=pd.read_csv(F/'protein_classes.csv')
cls=cls[cls.protein_class_desc.ne('unclassified')]
dom=pd.read_csv(F/'pfam_domains.csv').query('domain_type=="Pfam-A"')
summary=pd.read_csv(V/'transfer_summary.csv').query('test=="novel" and scope=="available"')
for metric,v in [('GO',jaccard(go,'go_id')),('Pfam',jaccard(dom,'source_domain_id')),('name',name_score()),
                 ('class',jaccard(cls,'pref_name')),('3D',structure_score()),('seq',sequence_score())]:
    matched=tab[tab.match.eq(metric)].set_index('assay').loc[nov.index]
    assert matched.shape[0]==len(nov)
    best=v.max(1,keepdims=True)
    mask=(np.abs(v-best)<1e-10)&(v>0)
    idx=best.ravel()>0
    assert np.allclose(best.ravel(),matched.score)
    for row,entry in zip(mask,matched.reference):
        assert '|'.join(sorted(ref.accession[row]))==entry
    for field,outcome in [('changes','active_pct'),('switches','flip_pct')]:
        actual=(100*nov[field]/nov.eligible).to_numpy()[idx]
        train=(100*ref[field]/ref.eligible).to_numpy()
        estimated=(mask[idx]@train)/mask[idx].sum(1)
        assert np.allclose(estimated,matched.loc[idx,'pred_'+outcome].astype(float))
        err=np.abs(actual-estimated)
        const=np.abs(actual-train.mean())
        m=summary.loc[summary.match.eq(metric)&summary.outcome.eq(outcome)].iloc[0]
        assert np.allclose([len(actual),err.mean(),const.mean(),np.mean(err-const)],[m.n,m.mae,m.flat_mae,m.delta])
    stat[metric+'_matched']=int(idx.sum())

# Pair counting rather than rank sums. Invariant collections have zero ECFP4 risk by construction.
rows=[]
def pair_auc(y,x):
    pos=x[y,None]
    neg=x[~y]
    return float(((pos>neg).sum()+.5*(pos==neg).sum())/(pos.size*neg.size)) if pos.size*neg.size else np.nan
for tag,d in [('novel',nov),('heldout',later)]:
    for subset,g in [('all',d),('any_fp_change',d[d.fp_changed_pool.gt(0)])]:
        for outcome in ['changes','switches']:
            y=g[outcome].to_numpy()>0
            x=(g.fp_changed_pool/g.registrations).to_numpy()
            rows.append(dict(test=tag,subset=subset,endpoint=outcome,n_assays=len(g),positive=int(y.sum()),auc=pair_auc(y,x)))
            assert not ((x==0)&y).any()
pd.DataFrame(rows).to_csv(HERE/'full_pool_sensitivity.csv',index=False,float_format='%.9g')
(HERE/'verification.json').write_text(json.dumps(stat,indent=2,sort_keys=True)+'\n',encoding='utf-8')
print(json.dumps(stat,indent=2))

