"""Compare raw SMILES preparation with archived chemistry, by assay."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from zipfile import ZipFile

from rdkit import rdBase
from tautomer_review import __version__, prepare
from tautomer_review.chemistry import fingerprint
from validate_r13 import SERIES, rows, check


def partition(values):
    ids = {}
    return [ids.setdefault(x, i) for i, x in enumerate(values)]


def verify(payload):
    name, group = payload
    summary = Counter(panels=1)
    mismatches = Counter()
    old, new = [], []
    with rdBase.BlockLogs():
        for r in group:
            summary['registrations'] += 1
            info = prepare(r['source_smiles'])
            summary[info.enumeration_status] += 1
            for a,b in (('parent_key','p_key'),('canonical_key','c_key'),
                        ('source_block','source_block')):
                if getattr(info,a) != r[b]:
                    mismatches[a] += 1
            diff = False
            for field in ('parent','canonical','achiral'):
                if getattr(info,field) != r[field]:
                    diff = True
                    if fingerprint(getattr(info, field)) != fingerprint(r[field]):
                        mismatches[field + '_fingerprint'] += 1
            if diff:
                if ':0]' in r['source_smiles']:
                    summary['different_text_with_zero_map'] += 1
                else:
                    mismatches['unexpected_text'] += 1
                summary['different_smiles_text'] += 1
            old.append(r['achiral'])
            new.append(info.achiral)
        if partition(old) != partition(new):
            # Record even a difference masked by the source connectivity rule.
            summary['panels_with_achiral_partition_difference'] += 1
            blocks = [r['source_block'] for r in group]
            for i, a in enumerate(blocks):
                for j in range(i):
                    before = a == blocks[j] or old[i] == old[j]
                    after = a == blocks[j] or new[i] == new[j]
                    if (old[i] == old[j]) != (new[i] == new[j]):
                        summary['different_pairs_achiral_only'] += 1
                    if before != after:
                        mismatches['actual_excluded_pairs'] += 1
    return summary, mismatches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    results = {}
    all_counts = Counter()
    errors = Counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for series, number, member in SERIES:
            assays = defaultdict(list)
            with ZipFile(args.data / f'Additional_file_{number}.zip') as z:
                for row in rows(z, member):
                    if row.get('reason','kept') == 'kept' and row.get('cohort',series) == series:
                        assays[row['assay']].append({k:row[k] for k in (
                            'compound','source_smiles','parent','canonical','achiral','source_block','p_key','c_key')})
            if not assays:
                raise ValueError("Missing panels for " + series)
            expected = sum(map(len, assays.values()))
            count = Counter()
            for stats, mismatch in pool.map(verify, sorted(assays.items(),key=lambda a:-len(a[1]))):
                count.update(stats)
                errors.update(mismatch)
            check(count['registrations'], expected, series)
            results[series] = dict(count)
            all_counts.update(count)
            print(series, dict(count), dict(errors), flush=True)
    data = dict(package_version=__version__,rdkit=rdBase.rdkitVersion,
                series=results, total=dict(all_counts), mismatches=dict(errors),
                status='failed' if errors else 'passed')
    txt = json.dumps(data, indent=2, sort_keys=True) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as f:
            f.write(txt)
    print(txt)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

