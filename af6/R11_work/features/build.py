"""Recover target features from ChEMBL release 37 and BindingDB 202612 with only the Python standard library."""
from pathlib import Path
import sqlite3,gzip,re,csv,hashlib,json,sys,collections
from bind import here,read,source
def importdb():
    db=sqlite3.connect(':memory:')
    db.row_factory=sqlite3.Row
    for f in sorted((here/'tables').glob('*.sql.gz')):
        tbl=f.name.split('.')[0]
        cols=[];created=False
        with gzip.open(f,'rt',encoding='utf8') as file:
            for s in file:
                if s.startswith('  '+chr(96)):
                    cols.append(s.split(chr(96))[1])
                if not s.startswith('INSERT INTO '):continue
                if not created:
                    db.execute(f'CREATE TABLE {tbl}('+','.join('"'+c+'"' for c in cols)+')')
                    created=True
                assert s.startswith('INSERT INTO '+chr(96)+tbl+chr(96)+' VALUES ')
                def unescape(x):
                    k=x.group()[1]
                    return {"'":"''",'\\':'\\','"':'"','n':'\n','r':'\r','t':'\t'}.get(k,k)
                db.execute(re.sub(r"\\.",unescape,s))
        print(tbl,db.execute('select count(*) from '+tbl).fetchone()[0],flush=True)
    assert db.execute("select name from version where name='ChEMBL_37'").fetchone()
    return db
def write(n,rows):
    with (here/n).open('w',newline='',encoding='utf8') as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0].keys()),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def unique(vals):return '|'.join(sorted(set(v for v in vals if v)))
def main(root):
    p,c,d=source(root)
    ids=sorted(set(p)|set(c)|set(d))
    db=importdb()
    db.execute("create table requested(accession primary key)")
    db.executemany('insert into requested values(?)',[(a,) for a in ids])
    for n in ('component_class','component_domains','component_go','component_synonyms'):
        db.execute(f'create index idx_{n} on {n}(component_id)')
    seqs=[dict(r) for r in db.execute("""select cs.* from component_sequences cs join requested using(accession)
    where component_type='PROTEIN' and tax_id=9606 order by accession""")]
    assert len(seqs)==len(set(r['accession'] for r in seqs))
    seqmap={r['accession']:r for r in seqs}
    print('missing',set(ids)-seqmap.keys())
    write('versions.csv',[dict(v) for v in db.execute('select * from version')])
    db.execute("create table rel as select accession,component_id from component_sequences cs join requested using(accession) where component_type='PROTEIN' and tax_id=9606")
    def get(table):
        return [dict(r) for r in db.execute(table)]
    domains=get("""select accession, r.component_id, domain_type, source_domain_id,domain_name, start_position,end_position
     from rel r join component_domains d using(component_id) join domains dd using(domain_id) order by accession,start_position""")
    classes=get("""select accession, r.component_id, p.protein_class_id, p.parent_id, p.pref_name,p.short_name, p.protein_class_desc,p.class_level
     from rel r join component_class d using(component_id) join protein_classification p using(protein_class_id) order by accession,p.protein_class_id""")
    gos=get("""select accession, r.component_id, d.go_id, g.parent_go_id,g.pref_name,g.class_level,g.aspect,g.path
     from rel r join component_go d using(component_id) join go_classification g using(go_id) order by accession,d.go_id""")
    aliases=get("""select accession, r.component_id,component_synonym,syn_type from rel r join component_synonyms d using(component_id) 
                 order by accession,syn_type,d.compsyn_id""")
    for u,v in [('pfam_domains.csv',domains),('protein_classes.csv',classes),('go_annotations.csv',gos),('aliases.csv',aliases)]:write(u,v)
    bdb=read(here/'bindingdb_names.csv')
    records=[]
    for acc in ids:
        ref=[r for r in bdb if r['accession']==acc]
        x=seqmap.get(acc)
        if x:
            s=x['sequence'];nm=x['description'];src='ChEMBL 37 component_sequences'
            assert hashlib.md5(s.encode()).hexdigest().lower()==x['sequence_md5sum'].lower(),acc
        else:
            assert acc=='Q96QP1' and len(ref)==1
            s=ref[0]['sequence'];nm=ref[0]['swiss_name'];src='BindingDB 202612 Swiss-Prot fields'
        pd=[r for r in domains if r['accession']==acc]
        assert all(r['domain_type']=='Pfam-A' and 0<r['start_position']<=r['end_position']<=len(s) for r in pd),acc
        cls=[r for r in classes if r['accession']==acc]
        go=[r for r in gos if r['accession']==acc and r['aspect']=='F' and r['go_id']!='GO:0003674']
        syn=[r for r in aliases if r['accession']==acc]
        gene=unique(r['component_synonym'] for r in syn if r['syn_type']=='GENE_SYMBOL')
        pathway=[r['protein_class_desc'].split('  ') for r in cls if r['protein_class_desc']!='unclassified']
        rec=dict(accession=acc,name=nm,sequence=s,length=len(s),source=src,component_id=x['component_id'] if x else '',gene=gene,
                 pfam=unique(r['source_domain_id'] for r in pd),pfam_names=unique(r['domain_name'] for r in pd),
                 pfam_ordered='|'.join(r['source_domain_id'] for r in pd),
                 protein_class=unique(r['pref_name'] for r in cls if r['protein_class_desc']!='unclassified'),
                 class_path=unique(' > '.join(v) for v in pathway),
                 class_l1=unique(v[0] for v in pathway),class_l2=unique(' > '.join(v[:2]) for v in pathway if len(v)>=2),
                 class_l3=unique(' > '.join(v[:3]) for v in pathway if len(v)>=3),
                 go_mf=unique(r['go_id'] for r in go),go_mf_names=unique(r['pref_name'] for r in go),
                 go_mf_l2plus=unique(r['go_id'] for r in go if r['class_level']>=2),
                 chembl_target=c.get(acc,''),r9_patent=p.get(acc,''),r10_patent=d.get(acc,''))
        records.append(rec)
    write('accessions.csv',records)
    counts={}
    for cohort,z in [('combined',records)]+[(k,[r for r in records if r[k]]) for k in ['chembl_target','r9_patent','r10_patent']]:
        counts[cohort]={'n':len(z),**{field:sum(bool(r[field]) for r in z) for field in ('name','sequence','gene','pfam','protein_class','class_l1','class_l2','class_l3','go_mf','go_mf_l2plus')}}
    print(counts)
    (here/'coverage.json').write_text(json.dumps(counts,indent=2))
if __name__=='__main__':main(here.parent.parent)

