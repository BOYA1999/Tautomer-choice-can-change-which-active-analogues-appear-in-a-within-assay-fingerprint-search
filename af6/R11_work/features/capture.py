"""Collect ChEMBL 37 tables using the official MySQL dump without a server."""
from pathlib import Path
import tarfile,sys,gzip,re,hashlib
def capture(f,out):
    out.mkdir(exist_ok=True)
    keep={'component_sequences','component_class','component_domains','domains','protein_classification','protein_class_synonyms','version','component_synonyms','component_go','go_classification','component_sequence','go_slim','protein_classification_synonyms','component_go_class','component_go_classification'}
    writer=None
    with tarfile.open(f,mode='r:gz',bufsize=1024*1024) as z:
        for m in z:
            if not m.name.endswith('.dmp'):continue
            with z.extractfile(m) as g:
                for b in g:
                    if b.startswith(b'CREATE TABLE '):
                        name=b.split(bytes([96]))[1].decode()
                        if writer:writer.close()
                        writer=gzip.open(out/(name+'.sql.gz'),'wb',compresslevel=1) if name in keep else None
                        print(name,flush=True)
                    if writer and (b.startswith(b'INSERT INTO ') or b.startswith(b'  ' ) or b.startswith(b'CREATE TABLE ')):
                        writer.write(b)
            break
    if writer:writer.close()
    print('Complete')
if __name__=='__main__':
    capture(Path(sys.argv[1]),Path(__file__).resolve().parent/'tables')

