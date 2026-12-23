"""Prepare fixed structure fingerprints and an order-free count baseline."""
from prepare import *
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator,MACCSkeys
import re
gen4=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
gen6=rdFingerprintGenerator.GetMorganGenerator(radius=3,fpSize=2048,includeChirality=False)
def one(s):
    m=Chem.MolFromSmiles(s)
    return tuple(DataStructs.BitVectToBinaryText(f) for f in (gen4.GetFingerprint(m),gen6.GetFingerprint(m),MACCSkeys.GenMACCSKeys(m)))
def fp():
    sm=pd.read_csv(cache/'strings.csv').smiles.tolist()
    pat=re.compile(r'\[[^\]]+\]|Br|Cl|%\d\d|.')
    seq=[pat.findall(s) for s in sm]
    vocab={c:i for i,c in enumerate(sorted({k for row in seq for k in row}))}
    cnt=np.zeros((len(sm),len(vocab)),dtype=np.uint16)
    for i,tok in enumerate(seq):cnt[i]=np.bincount([vocab[s] for s in tok],minlength=len(vocab))
    np.save(cache/'TokenCount.npy',cnt)
    with ProcessPoolExecutor(max_workers=int(os.environ.get('FP_JOBS','5'))) as pool:
        data=list(pool.map(one,sm,chunksize=120))
    for name,x in zip(fpnames,zip(*data)):
        np.save(cache/(name+'.npy'),np.frombuffer(b''.join(x),dtype=np.uint8).reshape(len(sm),-1))
        print(name,len(x),len(set(x)),flush=True)
if __name__=='__main__':fp()
