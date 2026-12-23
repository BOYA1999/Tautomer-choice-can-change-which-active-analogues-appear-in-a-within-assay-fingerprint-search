"""Compare standard InChIKey blocks and aromatic rings in the two controlled drawings."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors


def read_csv(path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, records):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument('--moses-library', type=Path, default=root/'data/lib_moses.csv')
    args = parser.parse_args()
    results = root/'results'
    path_inputs = results / 'paired_preprocessing.csv'
    path_lists = results / 'paired_neighbours.csv'
    path_members = root / 'data' / 'subset_membership.csv'
    inputs = {int(r['lib_pos']): r['raw_input'] for r in read_csv(path_inputs)}
    src_to_pos = {int(r['dedup_idx']): int(r['lib_pos']) for r in read_csv(path_members) if int(r['lib_pos']) in inputs}
    assert len(src_to_pos) == len(inputs)
    references = {}
    with args.moses_library.open(encoding='utf-8', newline='') as fh:
        for row in csv.DictReader(fh):
            k = int(row['idx'])
            if k in src_to_pos:
                references[src_to_pos[k]] = row['std_smiles']
    assert references.keys() == inputs.keys()
    lookup = {int(r['lib_pos']): r for r in read_csv(path_lists) if r['scheme'] == 'ecfp4'}
    details = []
    for pos in sorted(inputs):
        known = Chem.MolFromSmiles(references[pos])
        alternative = Chem.MolFromSmiles(inputs[pos])
        key_a, key_b = Chem.MolToInchiKey(known), Chem.MolToInchiKey(alternative)
        rings_a = rdMolDescriptors.CalcNumAromaticRings(known)
        rings_b = rdMolDescriptors.CalcNumAromaticRings(alternative)
        data = lookup[pos]
        both_first = all(int(data[f + '_worst']) == 1 for f in ('raw','canonical'))
        clear_cutoff = all(int(data[f + '_cutoff_tied']) == 0 for f in ('raw','canonical'))
        details.append(dict(lib_pos=pos, canonical_key=key_a, alternative_key=key_b,
                            first_block_same=int(key_a[:14]==key_b[:14]),
                            canonical_aromatic_rings=rings_a, alternative_aromatic_rings=rings_b,
                            aromatic_rings_lost=rings_a-rings_b, uniquely_first_both=int(both_first),
                            both_neighbour_cutoffs_clear=int(clear_cutoff), replaced=int(data['replaced'])))
    grouped = defaultdict(list)
    for r in details:
        for attr, level in [('InChIKey_first_block', 'same' if r['first_block_same'] else 'different'),
                            ('aromatic_rings', 'fewer_in_alternative' if r['aromatic_rings_lost']>0
                             else 'unchanged' if r['aromatic_rings_lost']==0 else 'more_in_alternative')]:
            grouped[attr, level, 'all'].append(r['replaced'])
            if r['uniquely_first_both']:
                grouped[attr, level, 'unique_first_both'].append(r['replaced'])
                if r['both_neighbour_cutoffs_clear']:
                    grouped[attr, level, 'unique_first_both_clear_cutoffs'].append(r['replaced'])
    summary = [dict(feature=attr, level=level, sample=sample, n=len(counts),
                    mean_replaced=sum(counts)/len(counts)) for (attr,level,sample),counts in sorted(grouped.items())]
    write_csv(results/'controlled_drawing_details.csv',details)
    write_csv(results/'controlled_drawing_summary.csv',summary)
    paths = (path_inputs, path_lists, path_members)
    canonical_input = "".join(f"{p}\t{references[p]}\n" for p in sorted(references))
    digests = {"controlled_canonical_smiles_by_position": hashlib.sha256(canonical_input.encode("utf-8")).hexdigest()}
    for path in paths:
        with path.open('rb') as fh:
            digests[path.name] = hashlib.file_digest(fh,'sha256').hexdigest()
    (results/'drawing_provenance.json').write_text(
        json.dumps(dict(rdkit=rdBase.rdkitVersion, sha256=digests),indent=2)+'\n',encoding='utf-8')
    for row in summary:
        print(row)


if __name__ == '__main__':
    main()

