"""Trace ChemBERTa tokenization for a public registration."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
from rdkit import Chem
from tokenizers import Tokenizer

base = Path(__file__).resolve().parents[1]


def extract(archive, tokenizer):
    expected = json.loads((base/'model_files.json').read_text(encoding='utf8'))
    digest = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    assert digest == expected['model_files']['chem/tokenizer.json']
    tok = Tokenizer.from_file(str(tokenizer))
    with ZipFile(archive) as z:
        with gzip.open(z.open('external/evidence/patent_structures.csv.gz'), 'rt', encoding='utf8') as f:
            records = [r for r in csv.DictReader(f) if r['assay']=='US20240226094_12177_1_Q96QP1_IC50'
                       and r['compound']=='BDBMID662358']
    assert len(records) == 1
    src = records[0]
    rows = []
    for name in ('parent','canonical'):
        mol = Chem.MolFromSmiles(src[name])
        Chem.RemoveStereochemistry(mol)
        smiles = Chem.MolToSmiles(mol, canonical=True)
        enc = tok.encode(smiles)
        interior = enc.tokens[1:-1]
        recovered = ''.join(interior)
        covered = {i for start,end in enc.offsets[1:-1] for i in range(start,end)}
        missing = [i for i in range(len(smiles)) if i not in covered]
        rows.append(dict(assay=src['assay'], compound=src['compound'], drawing=name, smiles=smiles,
                         interior_tokens=json.dumps(interior), interior_ids=json.dumps(enc.ids[1:-1]),
                         offsets=json.dumps(enc.offsets[1:-1]), rejoined=recovered,
                         missing_position_zero_based=missing[0] if missing else None, missing_character=smiles[missing[0]] if missing else None))
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode('utf8')


if __name__=='__main__':
    if not __debug__:
        raise ValueError('Leave Python assertions enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=base.parent/'Additional_file_2.zip')
    parser.add_argument('--tokenizer',type=Path,default=base/'models/chem/tokenizer.json')
    parser.add_argument('--out',type=Path,required=True,help='New CSV destination.')
    args = parser.parse_args()
    table = extract(args.archive, args.tokenizer)
    with args.out.open('xb') as dest:
        dest.write(table)
