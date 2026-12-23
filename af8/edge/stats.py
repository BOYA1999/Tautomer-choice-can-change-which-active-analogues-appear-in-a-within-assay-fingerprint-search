"""Tabulate descriptive rank-competition and list-exchange results after run.py."""
from run import B,D,make_input,vec,fp,write,SOURCES
import pandas as pd
import numpy as np

def auc(label,score):
    # Tied pairs receive one-half credit.
    y=np.asarray(label)==1
    if not y.any() or y.all(): return np.nan
    return (pd.Series(np.asarray(score)).rank(method='average')[y].mean()-(y.sum()+1)/2)/(~y).sum()

def annotate(g):
    key=['series','assay','query','side']
    alt=g[key+['base','before_ids','before_nM']].copy()
    alt['side']=alt.side.map({'P':'C','C':'P'})
    g=g.merge(alt.rename(columns={'base':'other','before_ids':'alt_ids','before_nM':'alt_nM'}),on=key,validate='1:1')
    slots=[]
    for row in g.itertuples():
        skip=set(row.before_ids.split('|')[:8])
        rem=[(cid,float(z)) for cid,z in zip(row.alt_ids.split('|'),row.alt_nM.split('|')) if cid not in skip]
        assert '|'.join(cid for cid,v in rem[:2])==row.selected
        slot=next((j+1 for j,(cid,v) in enumerate(rem) if 10*v<=row.nM+1e-10),0)
        assert int(row.prefix_hit or 0<slot<=2)==row.hit
        assert row.prefix_hit or (slot>0)==bool(row.other)
        slots.append(slot)
    g['slot']=slots
    g['path']=np.select([g.base>g.other,g.base<g.other,g.base==1],['start_only','other_only','both'],default='neither')
    g['rank_bin']=np.select([g.first_hit_rank==0,g.first_hit_rank<=8,g.first_hit_rank==9],['miss','1-8','9'],default='10')
    g['slot_bin']=np.select([g.slot==0,g.slot<=2],['none','1-2'],default='3+')
    assert g.loc[g.path=='neither','gain'].sum()==0 and g.loc[g.prefix_hit==1,'loss'].sum()==0
    return g

def pathways(g):
    rows=[]; strata=[]
    for s in SOURCES:
        z=g[g.series==s]
        late=z[(z.base==1)&(z.prefix_hit==0)]
        lost=z[z.loss==1]
        both=z[z.path=='both']; start=z[z.path=='start_only']; other=z[z.path=='other_only']
        rows.append(dict(series=s,lists=len(z),before=z.base.sum(),after=z.hit.sum(),gain=z.gain.sum(),loss=len(lost),
          net=z.delta.sum(),protected=z.prefix_hit.sum(),at_risk=len(late),first9=(late.first_hit_rank==9).sum(),
          lost9=(lost.first_hit_rank==9).sum(),first10=(late.first_hit_rank==10).sum(),lost10=(lost.first_hit_rank==10).sum(),
          only_one_in_lost=(lost.n_base_hits==1).sum(),loss_clear_decision=lost.clear_decision.sum(),loss_clear10=lost.clear10.sum(),
          both=len(both),both_at_risk=(both.prefix_hit==0).sum(),lost_both=both.loss.sum(),neither=(z.path=='neither').sum(),
          start_only=len(start),lost_start_only=start.loss.sum(),other_only=len(other),rescued_other_only=other.gain.sum(),
          failed_other_only=(other.slot>2).sum()))
        for variable in ['clear10','clear_decision','clear10_start','clear8_start','clear_fill','n_sub','rank_bin','turnover','path','slot_bin','side']:
            for label,t in z.groupby(variable):
                strata.append(dict(series=s,variable=variable,level=label,lists=len(t),before=t.base.sum(),after=t.hit.sum(),
                    protected=t.prefix_hit.sum(),at_risk=t.base.sum()-t.prefix_hit.sum(),gain=t.gain.sum(),loss=t.loss.sum(),
                    net=t.delta.sum(),both_hit_losses=t.loc[t.path.eq('both'),'loss'].sum(),alt_only=t.path.eq('other_only').sum()))
    detail=['series','assay','query','side','nM','path','first_hit_rank','n_base_hits','slot','gain','loss','n_sub',
            'selected','added','added_nM','removed','removed_nM','old_best','new_best','turnover','gap','near','clear10',
            'clear10_start','clear8_start','clear_fill','clear_decision','same_key']
    write(g.loc[g.delta.ne(0),detail],'displacements.csv')
    write(pd.DataFrame(rows),'pathways.csv')
    write(pd.DataFrame(strata),'strata.csv')

def paired_outcomes(q):
    rows=[]
    for s in SOURCES:
        m=q[q.series==s].copy()
        for label,z in [('all',m),('0-7',m[m.turnover<8]),('8-10',m[m.turnover>=8])]:
            p=z.hybrid_p-z.hit_p
            c=z.hybrid_c-z.hit_c
            rows.append(dict(series=s,turnover=label,queries=len(z),switches=z.switch.sum(),
                gain_lists=(p>0).sum()+(c>0).sum(),loss_lists=(p<0).sum()+(c<0).sum(),
                gain_only_queries=(p+c>0).sum(),loss_only_queries=(p+c<0).sum(),
                losses_both_directions=(p+c==-2).sum(),one_gain_one_loss=(p*c==-1).sum(),
                neither_changed=((p==0)&(c==0)).sum()))
            assert not (p+c==2).any()
    write(pd.DataFrame(rows),'paired_outcomes.csv')

def competition(q):
    records=[]; discrimination=[]; assays=[]
    for s in SOURCES:
        z=q[q.series==s].copy()
        z['smaller_gap']=-z.gap_min
        z['any_tie']=1-z.clear10
        for var in ['clear10','turnover','near_max']:
            for label,t in z.groupby(var):
                records.append(dict(series=s,variable=var,level=label,queries=len(t),assays=t.assay.nunique(),active_change=t.active_change.sum(),
                    switches=t.switch.sum(),switch_fraction=t.switch.mean(),both_hits=(t.hit_p*t.hit_c).sum()))
        for var in ['any_tie','smaller_gap','near_max','turnover']:
            a=[]
            for aid,t in z.groupby('assay'):
                m=auc(t.switch,t[var])
                if np.isfinite(m): a.append(m)
                assays.append(dict(series=s,assay=aid,score=var,queries=len(t),switches=t.switch.sum(),auc=m))
            discrimination.append(dict(series=s,score=var,queries=len(z),switches=z.switch.sum(),pooled_auc=auc(z.switch,z[var]),
                assays=z.assay.nunique(),mixed_assays=len(a),mean_within_auc=np.mean(a) if a else np.nan))
    write(pd.DataFrame(records),'competition.csv')
    write(pd.DataFrame(discrimination),'discrimination.csv')
    write(pd.DataFrame(assays),'assay_auc.csv')

def examples(g):
    out=[]
    from zipfile import ZipFile
    with ZipFile(D/'Additional_file_8.zip') as archive, archive.open('edge/case_candidates.csv') as src:
        selected=pd.read_csv(src,usecols=['series','query']).drop_duplicates()
    for s,cases in selected.groupby('series')['query']:
        d,_,_=make_input(s)
        for k in cases:
            aid,=g.loc[g.series.eq(s)&g['query'].eq(k),'assay'].unique()
            t=d[d.assay==aid].reset_index(drop=True)
            i,=np.flatnonzero(t.compound==k)
            mask=np.flatnonzero((t.source_block!=t.source_block.iat[i])&(t.achiral!=t.achiral.iat[i]))
            lib=[fp(x) for x in t.C]
            aa,p=vec(fp(t.P.iat[i]),lib,mask)
            bb,c=vec(lib[i],lib,mask)
            t['sp']=aa;t['sc']=bb
            t.loc[p,'rp']=range(1,len(p)+1);t.loc[c,'rc']=range(1,len(c)+1)
            sel=np.unique(np.r_[p[:11],c[:11]])
            for side,a,b in [('P',p,c),('C',c,p)]:
                L=g.loc[g.series.eq(s)&g['query'].eq(k)&g.side.eq(side)].iloc[0]
                ranking=t.compound.iloc[a[:10]].tolist()
                assert ranking==L.before_ids.split('|')
                keep=set(a[:8]);donor=[j for j in b if j not in keep]
                r={j:n for n,j in enumerate(donor,1)}
                for j in sel:
                    row=t.iloc[j]
                    out.append(dict(series=s,assay=aid,query=k,side=side,query_nM=L.nM,candidate=row.compound,candidate_nM=row.nM,
                        qualifies=int(row.nM*10<=L.nM+1e-10),P_rank=row.rp,P_score=row.sp,C_rank=row.rc,C_score=row.sc,
                        protected=int(j in keep),donor_slot=r.get(j),before=int(row.compound in ranking),
                        after=int(row.compound in L.after_ids.split('|'))))
    write(pd.DataFrame(out).sort_values(['series','query','side','C_rank']),'case_candidates.csv')

def main():
    f=pd.read_csv(B/'features.csv.gz')
    q=f[f.unique_first.eq(1)&f.fp_changed.eq(1)&f.available.eq(1)].copy()
    h=pd.read_csv(B/'lists.csv.gz')
    g=annotate(h[h.unique_first.eq(1)].copy())
    assert len(g)==2*len(q)
    assert g.path.eq('other_only').sum()==q.switch.sum()
    pathways(g)
    paired_outcomes(q)
    competition(q)
    examples(g)
    print('Verified %d orientations of %d primary queries.'%(len(g),len(q)))

if __name__=='__main__': main()
