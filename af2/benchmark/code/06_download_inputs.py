"""Verify both public source files previously placed in data/."""
import argparse
import hashlib
from pathlib import Path

DATA=Path(__file__).resolve().parents[1]/'data'
INPUTS={
    'moses': ('moses_dataset_v1.csv',
              'https://media.githubusercontent.com/media/molecularsets/moses/master/data/dataset_v1.csv',
              'bb47a94d347afd476d3828b5e26dceeabc42a2d8cf92a791d00349f22fea0d8b'),
    'chembl': ('chembl_37_chemreps.txt.gz',
               'https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_chemreps.txt.gz',
               'ea6181ce8dc7af41974e35b92e1febb0c9dcbe2c62f7ccc4a5d983ac19f696e7')
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',choices=['all',*INPUTS],nargs='?',default='all')
    args=parser.parse_args()
    DATA.mkdir(exist_ok=True)
    for key in INPUTS if args.source=='all' else [args.source]:
        name,url,expected=INPUTS[key]
        target=DATA/name
        if target.exists():
            with target.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                    raise ValueError(f'Existing file has a different SHA-256: {target}')
            print('Verified',name)
            continue
        raise FileNotFoundError(f"Provide {target.name} from {url} in data/")


if __name__=='__main__':
    main()
