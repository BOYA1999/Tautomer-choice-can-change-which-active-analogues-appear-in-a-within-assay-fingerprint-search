"""Independent row checks using the official SQLite archive. Needs 31 GB of temporary space."""
from pathlib import Path
import tarfile, hashlib, sys, json, tempfile, sqlite3, argparse, shutil
import pandas as pd, numpy as np
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
def check(db,R=R):
    con=sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    release=con.execute("select name from version where lower(name)='chembl_37'").fetchone()[0]
    v=pd.read_csv(R/'measurements.csv').sort_values('activity_id')
    con.execute("create temp table selected(activity_id integer primary key)")
    con.executemany('insert into selected values (?)',[(int(i),) for i in v.activity_id])
    rows=pd.read_sql_query("""select a.activity_id,a.molregno,a.assay_id,a.standard_type endpoint,
       a.standard_value nM,s.canonical_smiles source_smiles,s.standard_inchi_key ikey,
       m.chembl_id compound,b.chembl_id assay,t.chembl_id target,d.doi
       from selected sub cross join activities a on sub.activity_id=a.activity_id
       join molecule_dictionary m on a.molregno=m.molregno
       join compound_structures s on a.molregno=s.molregno
       join assays b on b.assay_id=a.assay_id
       join target_dictionary t on t.tid=b.tid join docs d on b.doc_id=d.doc_id
       where a.standard_relation='=' and a.standard_units='nM'
       and a.standard_flag=1 and a.data_validity_comment is null and a.potential_duplicate=0
       and b.assay_type='B' and b.relationship_type='D' and b.confidence_score=9
       and b.src_id=1 and b.variant_id is null and t.tax_id=9606 and t.target_type='SINGLE PROTEIN'
       order by a.activity_id""",con)
    con.close()
    assert len(v)==len(rows)
    for col in v.columns:
        if col=='nM': np.testing.assert_allclose(v[col].to_numpy(float),rows[col].to_numpy(float),rtol=1e-12,atol=0)
        else:assert (v[col].to_numpy()==rows[col].to_numpy()).all(),col
    meta=pd.read_csv(R/'assay_selection.csv').query('selected').set_index('assay')
    assert rows.doi.tolist()==rows.assay.map(meta.doi).tolist()
    return dict(release=release,verified_activity_ids=len(rows),verified_assays=rows.assay.nunique(),molecule_registrations=rows.molregno.nunique(),fields=list(rows.columns),result='all matched')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--database',type=Path,required=True)
    path=cli.parse_args().database
    def validate(db):
        primary=check(db)
        if (R/'repeat/measurements.csv').exists():
            primary['new_panels']=check(db,R/'repeat')
        return primary
    if path.name.endswith('tar.gz'):
        (ROOT/'work').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'work') as tmp:
            db=Path(tmp)/'source.db'
            with tarfile.open(path,'r|gz',bufsize=1024*1024) as tf:
                for m in tf:
                    if m.isfile() and m.name.endswith('chembl_37.db'):
                        print('Reading official database',m.size,flush=True)
                        with db.open('wb') as fh, tf.extractfile(m) as src:
                            shutil.copyfileobj(src,fh,1024*1024*8)
                        assert db.stat().st_size==m.size
                        break
            receipt=validate(db)
    else: receipt=validate(path)
    print(receipt,flush=True)
    (R/'source_verification.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
