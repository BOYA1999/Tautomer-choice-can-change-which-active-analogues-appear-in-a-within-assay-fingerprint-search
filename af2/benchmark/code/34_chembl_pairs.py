"""Match MOSES/ZINC records to ChEMBL 37 and retrieve the preselected partner."""
import argparse
import csv
import gzip
import json
import os
import random
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize

import lib_core as chem

ROOT = Path(__file__).resolve().parents[1]
SCHEMES = ('ecfp4', 'maccs', 'rdkit')
BACKGROUND_SIZE = 30_000


def zinc_key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return inchi.MolToInchiKey(mol) if mol is not None else None


def fingerprints(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return tuple(np.packbits(chem.fp_bits(mol, scheme)) for scheme in SCHEMES)


def stereo_free(smiles):
    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_zinc(pool, data, library):
    with (data / 'subset_membership.csv').open(encoding='utf-8') as handle:
        indices = {int(row['dedup_idx']): row for row in csv.DictReader(handle)}
    records = []
    with library.open(encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            source = int(row['idx'])
            if source in indices:
                member = indices[source]
                assert member['raw_smiles'] == row['raw_smiles']
                records.append((int(member['lib_pos']), source, row['raw_smiles'], row['std_smiles'], int(member['moses_row_0based'])))
    records.sort()
    keys = pool.imap(zinc_key, (r[3] for r in records), 250)
    groups = defaultdict(list)
    for (pos, source, raw, std, original), key in zip(records, keys, strict=True):
        if key:
            groups[key[:14]].append(dict(lib_pos=pos, dedup_idx=source, moses_row_0based=original, z_raw=raw, z_std=std, z_key=key))
    return groups


def select_pairs(path, zinc):
    rng = random.Random(11)
    matches, background, distinct_keys = defaultdict(list), [], set()
    total = 0
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        header = next(handle).rstrip().split('\t')
        fields = [header.index(k) for k in ('chembl_id', 'canonical_smiles', 'standard_inchi_key')]
        for line in handle:
            values = line.rstrip('\r\n').split('\t')
            cid, smiles, key = (values[i] for i in fields)
            if not smiles or '-' not in key:
                continue
            total += 1
            distinct_keys.add(key)
            record = (cid, smiles, key)
            if key[:14] in zinc:
                matches[key[:14]].append(record)
            if len(background) < BACKGROUND_SIZE:
                background.append(record)
            else:
                j = rng.randrange(total)
                if j < BACKGROUND_SIZE:
                    background[j] = record
    pairs = []
    for block, group in matches.items():
        cid, raw, key = min(group, key=lambda row: (row[1], row[0]))
        candidates = sorted({r[0] for r in group})
        for z in zinc[block]:
            pairs.append(dict(block=block, **z, chembl_id=cid, c_raw=raw, c_key=key,
                              n_candidates=len(candidates), candidate_ids='|'.join(candidates)))
    rng.shuffle(pairs)
    if not pairs:
        raise ValueError('No matched connectivity blocks.')
    summary = dict(eligible_chembl_records=total, distinct_chembl_keys=len(distinct_keys),
                   zinc_blocks=len(zinc), matched_blocks=len(matches),
                   multi_id_blocks=sum(len({r[0] for r in g}) > 1 for g in matches.values()),
                   candidate_ids=sum(len({r[0] for r in g}) for g in matches.values()))
    return pairs[:20_000], background, summary


def curate(pool, candidates, draw):
    raw_forms = sorted({r['c_raw'] for r in candidates} | {s for _, s, _ in draw})
    standard = dict(zip(raw_forms, pool.imap(chem.standardize_smiles, raw_forms, 64), strict=True))
    pairs = []
    default_rule = rdMolStandardize.TautomerEnumerator()
    previous_outputs = {standard[r['c_raw']] for r in candidates}
    for row in candidates:
        raw = row['c_raw']
        std = standard[raw]
        if std is None:
            continue
        row['c_std'] = std
        row['retained_by_previous_lookup'] = int(raw in previous_outputs)
        row['raw_identical'] = int(Chem.MolToSmiles(Chem.MolFromSmiles(row['z_raw'])) ==
                                   Chem.MolToSmiles(Chem.MolFromSmiles(raw)))
        row['post_identical'] = int(row['z_std'] == std)
        mol_a, mol_b = stereo_free(row['z_std']), stereo_free(std)
        row['post_same_without_stereo'] = int(mol_a == mol_b)
        row['matched_after_default_tautomer_without_stereo'] = ''
        if mol_a != mol_b:
            aligned = {Chem.MolToSmiles(default_rule.Canonicalize(Chem.MolFromSmiles(s))) for s in (mol_a, mol_b)}
            row['matched_after_default_tautomer_without_stereo'] = int(len(aligned) == 1)
        pairs.append(row)
    ids = {row['chembl_id'] for row in pairs}
    forms = {row['c_std'] for row in pairs}
    background = []
    for j, (cid, raw, key) in enumerate(draw):
        std = standard[raw]
        background.append(dict(sample_position=j, chembl_id=cid, raw_smiles=raw, standard_inchi_key=key,
                               std_smiles=std or '', standardizable=int(std is not None),
                               shares_partner_id=int(cid in ids), shares_standardized_partner_structure=int(std in forms)))
    return pairs, background


def search(pairs, background, fps, positions):
    from rank_exact import rank_bounds, words_and_counts
    import numba
    numba.set_num_threads(min(10, numba.get_num_threads()))
    targets = np.arange(len(pairs))
    summary = {}
    for cohort, rows in [('primary', background), ('no_duplicate_ids', [r for r in background if not r['shares_partner_id']])]:
        lib_ids = [positions[r['c_std']] for r in pairs] + [positions[r['std_smiles']] for r in rows]
        counts = {}
        for col, name in enumerate(SCHEMES):
            bits = np.stack([f[col] for f in fps])
            lib, lc = words_and_counts(bits[lib_ids])
            for kind, key in [('raw', 'z_raw'), ('standardized', 'z_std')]:
                query, qc = words_and_counts(bits[[positions[r[key]] for r in pairs]])
                best, worst = rank_bounds(lib, lc, query, qc, targets)
                prefix = f'{cohort}_{name}_{kind}'
                for i, row in enumerate(pairs):
                    row[prefix + '_best'] = int(best[i])
                    row[prefix + '_worst'] = int(worst[i])
                counts[name + '_' + kind] = {'inclusive': int(sum(best == 1)), 'unique': int(sum(worst == 1))}
        summary[cohort] = {'index_size': len(lib_ids), 'rank1': counts}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chembl', type=Path, default=ROOT/'data/chembl_37_chemreps.txt.gz')
    parser.add_argument('--library', type=Path, default=ROOT/'data/lib_moses.csv')
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    parser.add_argument('--workers', type=int, default=min(10, os.cpu_count() or 1))
    args = parser.parse_args()
    if not args.chembl.is_file():
        parser.error(f'ChEMBL 37 input is missing at {args.chembl}. Supply --chembl or populate data/.')
    args.output.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        zinc = load_zinc(pool, ROOT/'data', args.library)
        candidates, draw, meta = select_pairs(args.chembl, zinc)
        pairs, background = curate(pool, candidates, draw)
        valid_bg = [r for r in background if r['standardizable']]
        forms = sorted({r[key] for r in pairs for key in ('z_raw','z_std','c_std')} | {r['std_smiles'] for r in valid_bg})
        fps = list(pool.imap(fingerprints, forms, 100))
    meta.update(pairs=len(pairs), failed_pairs=len(candidates)-len(pairs),
                raw_identical=sum(r['raw_identical'] for r in pairs),
                post_identical=sum(r['post_identical'] for r in pairs),
                newly_identical=sum(not r['raw_identical'] and r['post_identical'] for r in pairs),
                lost_identity=sum(r['raw_identical'] and not r['post_identical'] for r in pairs),
                stereo_only=sum(not r['post_identical'] and r['post_same_without_stereo'] for r in pairs),
                default_tautomer_aligned=sum(r['matched_after_default_tautomer_without_stereo']==1 for r in pairs),
                background_draw=len(draw), background_valid=len(valid_bg),
                duplicate_ids=sum(r['shares_partner_id'] for r in valid_bg))
    meta.update(search(pairs, valid_bg, fps, {s:i for i,s in enumerate(forms)}))
    write_csv(args.output/'cross_pairs.csv', pairs)
    write_csv(args.output/'cross_background.csv', background)
    (args.output/'chembl_crossdb.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
