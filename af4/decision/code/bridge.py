"""Link the original denominators and changes in active counts to the fixed-budget pairs."""
from pathlib import Path
import pandas as pd,zipfile,sys,io
def run(root,archive):
    pairs=pd.read_csv(root/'chemistry.csv.gz')
    h=pd.read_csv(root/'lists.csv.gz')
    h=h[(h.method=='OtherForm') & (h.k==10) & h['first'].eq(1)]
    f=h.groupby(['series','assay','query'],as_index=False).agg(base=('base','sum'),combined=('hit','sum'),gain=('gain','sum'),loss=('loss','sum'))
    t=pairs[pairs['first'].eq(1)]
    x=t.merge(f,on=['series','assay','query'],validate='one_to_one')
    assert len(x)==len(t)
    assert (x.base==x.ecfp4_parent+x.ecfp4_canonical).all() and (x.combined-x.base==x.gain-x.loss).all()
    assert x.loc[x.base.eq(0),'combined'].eq(0).all()
    counts=[];details=[]
    with zipfile.ZipFile(archive) as z:
        for c,y in x.groupby('series'):
            old=pd.read_csv(io.BytesIO(z.read('external/evidence/'+c+'_rankings.csv.gz')),compression='gzip')
            b=old[old.unique_first.eq(1)]
            d=b[b.fp_changed.eq(1)]
            a=d[d.available.eq(1)]
            joined=y.merge(a[['assay','query','switch','active_number','active_change']],on=['assay','query'],validate='one_to_one')
            if c=='patent':assert len(joined)==len(a)==len(y)
            assert len(joined)==len(y) and (joined['switch']==joined.base.eq(1)).all()
            assert joined['switch'].sum()==b['switch'].sum()
            sw=joined[joined['switch'].eq(1)]
            match=0
            for itm in b[b['switch'].eq(1)].itertuples():
                assert (itm.active_P==itm.active_C)==(itm.active_number==0)
                match+=int(itm.active_P==itm.active_C)
            assert match==sw.active_number.eq(0).sum()
            refs=b[['assay','query','P_ids','C_ids']]
            per_side=h[h.series.eq(c)].merge(refs,on=['assay','query'],validate='many_to_one')
            substitutions=[]
            for e in per_side.itertuples():
                original=set(getattr(e,e.side+'_ids').split('|')[:10])
                substitutions.append(len(set(e.selected.split('|'))-original))
            assert len(substitutions)==2*len(y)
            strict=b[b.same_key.eq(1)&b.clear10.eq(1)]
            possible=strict[strict.fp_changed.eq(1)&strict.available.eq(1)]
            assert int(possible['switch'].sum())==int(strict['switch'].sum())
            counts.append(dict(series=c,strict_full=len(strict),strict_opportunities=len(possible),strict_switches=int(strict['switch'].sum()),unchanged=substitutions.count(0),one_substitution=substitutions.count(1),two_substitutions=substitutions.count(2),original_unique=len(b),fingerprint_change=len(d),opportunity_in_original=len(a),both_length_and_opportunity=len(y),switches=len(sw),switch_equal_count=match,gain=int(y.gain.sum()),loss=int(y.loss.sum()),queries_with_gain_or_loss=int((y.gain+y.loss).gt(0).sum()),switch_to_both=int(sw.combined.eq(2).sum()),switch_to_neither=int(sw.combined.eq(0).sum()),switch_still_split=int(sw.combined.eq(1).sum())))
            details.append(joined[['series','assay','query','base','combined','gain','loss','switch','active_number','active_change']])
    frame=pd.DataFrame(counts)
    print(frame.to_string(index=False))
    frame.to_csv(root/'denominators.csv',index=False,lineterminator='\n')
    pd.concat(details).to_csv(root/'query_transitions.csv',index=False,lineterminator='\n')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
