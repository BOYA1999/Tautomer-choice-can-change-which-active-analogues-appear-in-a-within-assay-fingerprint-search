"""Run a paired, prewarmed ECFP4 preprocessing benchmark on the fixed query IDs."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import psutil
from rdkit import Chem

import lib_core as chem
from query_inputs import direct, expanded, read_queries

ROOT = Path(__file__).resolve().parents[1]
BINS = ((2,2), (3,3), (4,5), (6,8), (9,16))


def describe(records):
    summary = {}
    for key in ('standard', 'expanded'):
        times = [float(r[f'preprocess_{key}_ms']) for r in records]
        if not times:
            raise ValueError('Empty time stratum.')
        summary[key + '_median_ms'] = float(np.median(times))
        summary[key + '_p95_ms'] = float(np.percentile(times, 95))
    return summary


def write_groups(records, folder):
    rows = []
    for lo, hi in BINS:
        group = [r for r in records if lo <= int(r['input_family']) <= hi]
        rows.append(dict(family_min=lo, family_max=hi, n=len(group), **describe(group)))
    if sum(r['n'] for r in rows) != len(records):
        raise ValueError('A query falls outside the reported family sizes.')
    with (folder/'paired_times_by_family.csv').open('w',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    parser.add_argument('--summarize-only', action='store_true', help='Recompute group summaries from an existing measured series.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output/'paired_preprocessing.csv'
    if args.summarize_only:
        with dest.open(encoding='utf-8') as f:
            write_groups(list(csv.DictReader(f)), args.output)
        return
    inputs = read_queries(ROOT/'data')
    ids = np.array(list(inputs))
    with np.load(ROOT/'data/fp/ecfp4.npz') as d:
        np.testing.assert_array_equal(ids,np.flatnonzero(d['is_query'] * d['mask_q_raw_tautomer']))
        expected_direct = d['q_std_tautomer'][ids]
        expected_raw = d['q_raw_tautomer'][ids]
    expected_expand = np.load(ROOT/'results/qexp_ecfp4_K3.npy', mmap_mode='r')[ids]
    proc = psutil.Process()
    available = proc.cpu_affinity()
    core = available[min(2,len(available)-1)]
    proc.cpu_affinity([core])
    try:
        te = chem.new_tautomer_enumerator()
        for j, i in enumerate(ids):
            np.testing.assert_array_equal(np.packbits(chem.fp_bits(Chem.MolFromSmiles(inputs[i]), 'ecfp4')), expected_raw[j])
        for i in ids[:30]:
            direct(inputs[i],'ecfp4')
            expanded(inputs[i],'ecfp4',te,3)
        times = np.empty((len(ids),3,2))
        sizes = np.zeros(len(ids), dtype=int)
        for rep in range(3):
            for j in np.random.default_rng(20261208 + rep).permutation(len(ids)):
                raw = inputs[ids[j]]
                for m in ((0,1) if (j+rep)%2==0 else (1,0)):
                    start = time.perf_counter_ns()
                    if m == 0:
                        value = direct(raw,'ecfp4')
                    else:
                        value, family_size = expanded(raw,'ecfp4',te,3)
                    times[j,rep,m] = (time.perf_counter_ns()-start)/1e6
                    if rep == 0:
                        np.testing.assert_array_equal(value, expected_direct[j] if m==0 else expected_expand[j])
                        if m == 1:
                            sizes[j] = family_size
    finally:
        proc.cpu_affinity(available)
    med = np.median(times, axis=1)
    records = [dict(lib_pos=int(i),raw_input=inputs[i],input_family=int(sizes[j]),
                    preprocess_standard_ms=med[j,0],preprocess_expanded_ms=med[j,1]) for j,i in enumerate(ids)]
    with dest.open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    write_groups(records, args.output)
    stats = describe(records)
    summary = dict(n=len(ids),repeats=3,logical_cpu=core)
    for method, key in [('standard','standardize_and_fp'),('expanded','expand_and_fp')]:
        summary[key] = {stat+'_ms':stats[f'{method}_{stat}_ms'] for stat in ('median','p95')}
    (args.output/'paired_preprocessing.json').write_text(json.dumps(summary, indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
