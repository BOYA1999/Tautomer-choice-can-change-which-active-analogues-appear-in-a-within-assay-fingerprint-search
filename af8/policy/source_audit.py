"""Post hoc sensitivity to activity intervals in the source patent tables.
The exclusion is at panel level, without inferring exact potencies.
"""
from policy import D, B, SERIES, save, structure_rows, summarize
from strict import states
import pandas as pd

from zipfile import ZipFile

# Manual classifications and table references are external inputs.
with ZipFile(D/'Additional_file_8.zip') as archive, archive.open('policy/patent_screen.csv') as src:
    selected = pd.read_csv(src, usecols=['assay','review','target_checked','source_table','source_url'],
                           dtype=str, keep_default_na=False).set_index('assay',verify_integrity=True)
CATEGORICAL = set(selected.index[selected.review.eq('categorical_present')])
INDEX = set(selected.index[selected.target_checked.isin(['GSK3B','IP6K1'])])
GSK, = selected.index[selected.target_checked.eq('GSK3B')]
assert INDEX <= CATEGORICAL

def audit():
    t=pd.read_csv(B/'threshold_lists.csv.gz')
    panel_rows=[]; outcomes=[]; traces=[]
    for s in SERIES[2:]:
        z=structure_rows(s)
        u=t[t.series==s]
        assert u.unique_first.eq(1).all() and u.fp_changed.eq(1).all()
        for a, rows in z.groupby('assay'):
            q=u[(u.assay==a)&(u.side=='P')]
            o=q[q.eligible==1]
            if not len(o):
                continue
            assert rows.nM.notna().all()
            low=rows.nM.nunique()/len(rows)<0.25
            assert low==(a in CATEGORICAL)
            target,table,review,url=selected.loc[a,['target_checked','source_table','review','source_url']]
            per=dict(series=s,assay=a,entry_doi=rows.entrydoi.iloc[0],
                     retained_registrations=len(rows),distinct_nM=rows.nM.nunique(),
                     fraction_distinct=rows.nM.nunique()/len(rows),
                     manually_checked=int(bool(target)),review=review,target_checked=target,source_table=table,
                     source_url=url,
                     unique_changed=len(q),opportunity=len(o),strict_opportunity=int(o.strict_available.sum()),
                     switching_queries=int(o.switch.sum()),multi_registered=int(rows.multi_value.sum()))
            panel_rows.append(per)
            if a==GSK:
                rowset=rows.set_index('compound')
                d=u[u.assay.eq(GSK)&u.switch.eq(1)&u.eligible.eq(1)]
                assert len(d)==2*d['query'].nunique()
                for r in d[d.base_hits.notna()].itertuples(index=False):
                    for mid in r.base_hits.split('|'):
                        j=rowset.loc[mid]
                        traces.append(dict(series=s,assay=a,query=r.query,query_nM=r.query_nM,
                                side_with_hit=r.side,candidate=mid,archived_nM=j.nM,
                                source_records=j.n_rows,minimum_nM=j.low,maximum_nM=j.high))
        for subset,removed in [('all_primary',set()),('omit_GSK3B_IP6K1',set(INDEX)),
                               ('omit_documented_panels',set(CATEGORICAL))]:
            w=u[~u.assay.isin(removed)]
            for rule in ['inclusive','strict']:
                if rule=='strict':
                    g=w[w.strict_available==1].copy()
                    for k in ['base','adaptive','hybrid']:
                        g[k]=g[k+'_strict']
                else:
                    g=w[w.eligible==1].copy()
                g=states(g)
                assert g[g.state=='neither'][['adaptive','hybrid']].sum().sum()==0
                out=summarize(g,subset,[],[])
                out.update(rule=rule,changed_unique_queries=len(w)//2,
                           switches=int(g.state.isin(['P_only','C_only']).sum()//2))
                outcomes.append(out)
    panels=pd.DataFrame(panel_rows)
    assert set(panels.loc[panels.review=='categorical_present','assay'])==set(CATEGORICAL)
    assert set(panels.assay)==set(selected.index)
    trace=pd.DataFrame(traces)
    results=pd.DataFrame(outcomes)
    save(panels,'patent_screen.csv')
    save(trace,'GSK3B_switches.csv')
    save(results,'patent_exclusions.csv')
    print(results[['series','cohort','rule','panels','changed_unique_queries','queries','switches',
                   'lists','base','adaptive','hybrid','adaptive_vs_base_gain','adaptive_vs_base_loss']].to_string(index=False))
if __name__=='__main__':audit()
