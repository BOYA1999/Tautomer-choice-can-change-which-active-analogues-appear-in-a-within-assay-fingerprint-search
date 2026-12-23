"""Secondary diagnostics. The ranking files are not modified."""
from prepare import *
def calculate():
    x=pd.read_csv(cache/'mapped.csv')
    x=x.loc[x['query'] & x.omit.eq(0)].reset_index(drop=True)
    q=pd.read_csv(out/'queries.csv.gz')
    assert (x.compound==q.compound).all() and (x.assay==q.assay).all()
    # The recorded token diagnostics are compared against external files.
    nh=(x.P.str.replace('[nH]','n',regex=False)==x.C.str.replace('[nH]','n',regex=False)) & (x.P!=x.C)
    print('Pairs equal after substituting n for [nH]',int(nh.sum()))
    csv(x.loc[nh,['series','assay','compound','P','C']],out/'identical_inputs.csv')
    qp=q.loc[q.compound.eq('BDBMID730884') & q.assay.eq('US20250122183_12820_6_Q92993_Ki')].iloc[0]
    gi=x.loc[qp.name]
    data=pd.read_csv(cache/'mapped.csv')
    data=data.loc[data.assay.eq(gi.assay)].reset_index(drop=True)
    tops=np.load(out/'top10.npz')
    rows=[]
    for m in main+extra:
        for j,side in enumerate('PC'):
            for k,idx in enumerate(tops[m][qp.name,j]):
                v=data.loc[idx]
                rows.append(dict(model=m,form=side,query=gi.compound,query_string=gi[side],self_unique_both=qp[m+'_u'],rank=k+1,neighbour=v.compound,nM=v.nM,tenfold=int(10*v.nM<=gi.nM+1e-10)))
    csv(pd.DataFrame(rows),out/'KAT5_example.csv')
    # Descriptive follow-up to the patent switches already identified by ECFP4.
    switched=q[(q.series=='patent') & (q.ECFP4_u==1) & (q.ECFP4_hitP!=q.ECFP4_hitC)]
    assert switched['diff'].all() and switched.available.all()
    src=pd.read_csv(cache/'mapped.csv')
    ids=[]
    for i,row in switched.iterrows():
        pool=src[src.assay==row.assay].reset_index(drop=True)
        def wins(m,j):
            a=pool.iloc[tops[m][i,j]]
            return set(a.loc[(10*a.nM<=row.nM+1e-10),'compound'])
        good=0 if row.ECFP4_hitP else 1
        ref=wins('ECFP4',good)
        assert ref and not wins('ECFP4',1-good)
        for m in main+extra:
            hit=wins(m,good);miss=wins(m,1-good)
            ids.append(dict(assay=row.assay,compound=row.compound,original_hit_side='PC'[good],model=m,reference_ids='|'.join(sorted(ref)),ids_on_hit_side='|'.join(sorted(hit)),ids_on_missed_side='|'.join(sorted(miss)),same_on_missed=int(bool(ref&miss)),same_on_both=int(bool(ref&miss&hit)),any_on_missed=int(bool(miss)),any_on_both=int(bool(hit and miss)),none_on_both=int(not (hit or miss))))
    cases=pd.DataFrame(ids)
    csv(cases,out/'switch_cases.csv')
    print(cases.groupby('model').sum(numeric_only=True).to_string())
    records=[]
    for name in series:
        t=q.loc[q.series.eq(name)&q['diff'].eq(1)&q.available.eq(1)]
        first=t.assay.value_counts().index[0]
        for cond,s in [('all',t),('largest_only',t[t.assay==first]),('omit_largest',t[t.assay!=first]),('unique',t[t.unique.eq(1)]),('ECFP4_first',t[t.ECFP4_u.eq(1)]),('collision',t[t.chem_collision.eq(1)]),('different_tokens',t[t.chem_collision.eq(0)])]:
            for m in main+extra:
                h=s[m+'_hitP']+s[m+'_hitC']
                old=s.ECFP4_hitP+s.ECFP4_hitC
                row=dict(series=name,largest=first,scope=cond,model=m,n=len(s),panels=s.assay.nunique(),both_miss=int(h.eq(0).sum()),one_miss=int(h.eq(1).sum()),both_hit=int(h.eq(2).sum()),miss_pct=100*(1-h.mean()/2),random_pct=100*s.random_miss.mean(),delta=50*(old-h).mean(),from_no_hit_to_any=int(((old==0)&(h>0)).sum()),from_any_to_no_hit=int(((h==0)&(old>0)).sum()),both_retrieved_when_ECFP4_split=int(((old==1)&(h==2)).sum()),both_missed_when_ECFP4_split=int(((old==1)&(h==0)).sum()))
                records.append(row)
    csv(pd.DataFrame(records),out/'opportunity_detail.csv')
    print('All diagnostics passed.')
if __name__=='__main__':calculate()
