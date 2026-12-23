"""Reconstruct the compact inputs from the six benchmark matrices."""
from pathlib import Path
import hashlib, json, lzma, sys, zipfile
import numpy as np
ROOT=Path(__file__).resolve().parent
source=Path(sys.argv[1])
out=ROOT/'inputs'
with zipfile.ZipFile(out/'benchmark.zip') as z:
    manifest=json.loads(z.read('MATRIX_MANIFEST.json'))
# Validate the entire set before writing anything. FP matrices from other builds may have the same shape.
for name, meta in manifest.items():
    path = source / Path(name).name
    with path.open('rb') as fh:
        if hashlib.file_digest(fh, 'sha256').hexdigest() != meta['sha256']:
            raise ValueError('Matrix differs from the benchmark manifest: ' + path.name)
for name in ('variants.npz', 'index.xz', 'atom_order.npz'):
    if (out / name).exists():
        raise FileExistsError('Use a fresh work copy without ' + name)
checks={}
for kind in ('ecfp4','ecfp6','atompair','maccs','torsion','rdkit'):
    f=source/(kind+'.npz')
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    expected=manifest['data/fp/'+f.name]['sha256']
    if digest != expected:raise ValueError('File changed: '+f.name)
    with np.load(f) as d:
        m=d['is_query'].astype(bool)
        bits=d['lib_std']
        perm=d['q_raw_shuffle']
        assert m.sum()==2000 and d['mask_q_raw_shuffle'][m].all()
        checks[kind]=np.bitwise_xor(bits[m],perm[m])
        if kind=='ecfp4':
            ids=np.flatnonzero(m&d['mask_q_raw_tautomer']&d['mask_q_raw_charge']&d['mask_q_raw_salt']&d['mask_q_raw_shuffle'])
            assert len(ids)>0
            np.savez_compressed(out/'variants.npz',ids=ids,**{k:d['q_raw_'+k][ids] for k in ['charge','salt','tautomer','shuffle']})
            assert bits.shape==(100000,256)
            with lzma.open(out/'index.xz','wb',preset=4) as f0:
                f0.write(bits.tobytes())
np.savez_compressed(out/'atom_order.npz',**checks)
