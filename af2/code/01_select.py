"""Select assay panels before fingerprinting or inspecting search outcomes."""
from pathlib import Path
import sqlite3, argparse
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SEL=ROOT/'results'
def main(reserve=None):
    cli=argparse.ArgumentParser()
    cli.add_argument('--db',type=Path,required=True)
    args=cli.parse_args()
    c=sqlite3.connect(args.db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    assert any(row[0].lower()=='chembl_37' for row in c.execute('select name from version'))
    c.execute('pragma temp_store=memory')
    c.execute('pragma cache_size=-400000')
    c.execute('pragma mmap_size=1000000000')
    SEL.mkdir(exist_ok=True)
    sql="""SELECT a.assay_id, a.chembl_id assay, a.doc_id, d.doi, d.year,
    t.chembl_id target, t.pref_name target_name, a.description
    FROM assays a JOIN target_dictionary t ON t.tid=a.tid JOIN docs d ON a.doc_id=d.doc_id
    WHERE t.tax_id=9606 AND t.target_type='SINGLE PROTEIN'
    AND a.assay_type='B' AND a.relationship_type='D' AND a.confidence_score=9
    AND a.src_id=1 AND a.variant_id IS NULL AND d.doi IS NOT NULL AND d.doi<>''"""
    meta=pd.read_sql_query(sql,c)
    print('Direct human literature assays:',len(meta),flush=True)
    c.execute('create temp table eligible(assay_id integer primary key)')
    c.executemany('insert into eligible values (?)',((int(x),)for x in meta.assay_id))
    sql="""SELECT v.activity_id,v.assay_id,v.molregno,v.standard_type endpoint,
       cast(v.standard_value as real) AS nM FROM activities v
       WHERE v.standard_flag=1 AND v.standard_type IN ('Ki','IC50') AND v.standard_units='nM'
       AND v.standard_relation='=' AND cast(v.standard_value as real)>0
       AND v.potential_duplicate=0 AND v.data_validity_comment IS NULL
       AND v.standard_upper_value IS NULL AND v.assay_id IN (SELECT assay_id FROM eligible)"""
    allv=pd.read_sql_query(sql,c)
    print('Clean measurements:',len(allv),flush=True)
    keys=['assay_id','endpoint']
    v=allv.groupby(keys+['molregno'],as_index=False).nM.median()
    v['active']=v.nM.le(1000)
    count=v.groupby(keys,as_index=False).agg(n=('molregno','size'),active=('active','sum'))
    count=count.merge(meta,on='assay_id',how='left')
    size=count.n.ge(60) if reserve is None else count.n.between(40,59)
    count=count[size&(count.active>=10)&(count.n-count.active>=10)].copy()
    count=count.sort_values(['n','assay_id','endpoint'],ascending=[False,True,True])
    keep=[];targets=set();papers=set()
    if reserve is not None:
        targets.update(reserve.target)
        papers.update(reserve.doi.str.lower())
    for r in count.itertuples():
        ok=r.target not in targets and r.doi.lower() not in papers
        keep.append(ok)
        if ok:
            targets.add(r.target);papers.add(r.doi.lower())
    count['selected']=keep
    count['set']=np.where(~count.selected,'not_selected',np.where(count.selected.cumsum()<=60,'A','B'))
    if reserve is not None:count.loc[count.selected,'set']='C'
    count.to_csv(SEL/'assay_selection.csv',index=False)
    sel=count[count.selected].copy()
    print('Eligible, selected, selected entries:',len(count),len(sel),sel.n.sum(),flush=True)
    print(sel[['assay','target','target_name','endpoint','year','n','active']].head(12).to_string(index=False),flush=True)
    rows=allv.merge(sel[keys+['assay','target']],on=keys).sort_values(['assay_id','endpoint','molregno','activity_id'])
    c.execute('create temp table wanted (molregno integer primary key)')
    c.executemany('insert into wanted values (?)',((int(x),)for x in rows.molregno.unique()))
    mol=pd.read_sql_query("""SELECT w.molregno, m.chembl_id compound, s.standard_inchi_key ikey, s.canonical_smiles source_smiles
       FROM wanted w LEFT JOIN molecule_dictionary m ON w.molregno=m.molregno
       LEFT JOIN compound_structures s ON s.molregno=w.molregno""",c)
    rows=rows.merge(mol,on='molregno',how='left',validate='many_to_one')
    rows.to_csv(SEL/'measurements.csv',index=False)
    print('Archived input:',len(rows),'records,',rows.molregno.nunique(),'unique registrations.',flush=True)
if __name__=='__main__': main()
