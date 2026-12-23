"""Independent, read-only checks for the numerical analyses. Use Python 3.9+ without -O.

Run from the unpacked analysis tree. Pass the directory holding the archived
Additional_file_2.zip and Additional_file_6.zip as the optional first argument,
or set SUBMISSION. No imports from the analysis programs. Trust the saved
scaffold labels, atom descriptors, score-gap features and source rankings.
Reconstruct all query splits and paired decisions, then verify fitted estimates
using the penalized likelihood gradient and test scores by direct substitution.
This check does not recalculate molecular graphs or bootstrap intervals.
"""
import csv
import gzip
import io
import math
import os
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

if not __debug__:
    raise SystemExit("Enable Python assertions (omit -O).")
ROOT = Path(__file__).resolve().parents[1]
ARCH = Path(sys.argv[1] if len(sys.argv) > 1 else
            os.environ['SUBMISSION'])
ORDER = ('initial', 'additional', 'patent', 'heldout', 'extension')
TRAIN = ORDER[:2]
STRUCT = ('results/structures.csv', 'results/repeat/structures.csv',
          'external/evidence/patent_structures.csv.gz',
          'R10_work/output/patent_structures.csv.gz',
          'R11_work/extension/output/patent_structures.csv.gz')
RANK = tuple('external/evidence/' + s + '_rankings.csv.gz' for s in ORDER[:3]) + (
    'R10_work/metrics/run/rankings.csv.gz', 'R11_work/extension/run/rankings.csv.gz')
METHODS = ('base', 'adaptive', 'hybrid')
PAIRS = [('adaptive', 'base'), ('hybrid', 'base'), ('adaptive', 'hybrid')]


def records(name, archive=None):
    def parse(f):
        stream = gzip.GzipFile(fileobj=f) if name.endswith('.gz') else f
        with io.TextIOWrapper(stream, encoding='utf-8-sig', newline='') as text:
            yield from csv.DictReader(text)

    if archive:
        with ZipFile(ARCH / f'Additional_file_{archive}.zip') as z, z.open(name) as f:
            yield from parse(f)
    else:
        with open(ROOT / name, 'rb') as f:
            yield from parse(f)


def key(row):
    return row['series'], row['assay'], row['query']


def indexed(path, fields):
    data = {}
    for r in records(path):
        k = key(r)
        assert k not in data
        data[k] = tuple(r[x] for x in fields)
    return data


def decide(left, right):
    common = set(left).intersection(right)
    adaptive = common.copy()
    # Alternating visits to equal ranks give priority to the starting list.
    for pair in zip(left, right):
        for candidate in pair:
            if len(adaptive) < 10:
                adaptive.add(candidate)
    hybrid = list(dict.fromkeys(left[:8] + right))[:10]
    adaptive = [i for i in dict.fromkeys(left + right) if i in adaptive]
    assert len(set(adaptive)) == len(set(hybrid)) == len(set(left)) == 10
    return dict(base=left, adaptive=adaptive, hybrid=hybrid)


def rebuild():
    accessions = {r['chembl_id']: r['accession']
                  for r in records('external/evidence/prior_accessions.csv', 2)}
    scaffold = indexed('chem/registry.csv.gz', ['scaffold', 'generic'])
    chem_names = ['arom_nn', 'n5', 'n6', 'ring_hetero_count', 'heavy_atoms']
    edge_names = ['gap_min', 'near_max', 'switch', 'hit_p', 'hit_c', 'turnover',
                  'active_change', 'available', 'fp_changed', 'unique_first', 'clear10']
    chem = indexed('chem/features.csv.gz', chem_names + ['scaffold', 'generic'])
    edge = indexed('edge/features.csv.gz', edge_names)
    prior = {'', 'ACYCLIC', 'NONE'}
    generic = prior.copy()
    targets = set()
    used = set()
    cases, decisions, splits = {}, {}, {}
    for s, struct, ranks, archive in zip(ORDER, STRUCT, RANK, [2, 2, 2, 6, 6]):
        assays = defaultdict(dict)
        accession, typed, coarse, overlap = {}, set(), set(), set()
        for r in records(struct, archive):
            if r.get('reason', 'kept') != 'kept' or r.get('cohort', s) != s:
                continue
            a, i = r['assay'], r['compound']
            k = s, a, i
            assert k in scaffold and i not in assays[a] and a not in used
            acc = r.get('uniprot') or accessions[r['target']]
            assert acc == accession.setdefault(a, acc)
            t, g = scaffold[k]
            typed.add(t)
            coarse.add(g)
            if t in prior:
                overlap.add(a)
            assays[a][i] = (Decimal(r['nM']), r['source_block'], r['achiral'],
                            r['same_fp'] == 'False', r['same_key'] == 'True')
        used.update(assays)
        for r in records(ranks, archive):
            if r.get('cohort', s) != s or r.get('method', 'ECFP4') != 'ECFP4':
                continue
            a, i = r['assay'], r['query']
            k = s, a, i
            potency, block, achiral, changed, same_key = assays[a][i]
            assert k not in splits and potency <= 1000
            assert abs(potency - Decimal(r['query_nM'])) < Decimal('1e-7')
            assert changed == bool(int(r.get('fp_changed', r.get('vector_changed'))))
            unique, clear = int(r['unique_first']), int(r['clear10'])
            P, C = [r[x + '_ids'].split('|')[:10] for x in 'PC']
            choices = dict(P=decide(P, C), C=decide(C, P))
            cutoff = potency / 10
            allowed = {j for j, v in assays[a].items() if v[1] != block and v[2] != achiral}
            assert set(P + C) <= allowed
            hits = {j for j in allowed if assays[a][j][0] <= cutoff}
            active = {j for j in set(P + C) if assays[a][j][0] <= 1000}
            eligible = bool(unique and changed and hits)
            t, g = scaffold[k]
            assert (t, g) == chem[k][-2:]
            novel = s not in TRAIN and t not in prior
            unseen = s not in TRAIN and g not in generic
            new_target = s not in TRAIN and accession[a] not in targets
            strict = novel and unseen and new_target
            flags = dict(eligible=eligible, novel=novel, newgeneric=unseen,
                         panel_new=s not in TRAIN and a not in overlap, target_new=new_target,
                         strict=strict, clean=bool(novel and same_key and clear))
            splits[k] = dict(accession=accession[a], scaffold=t, generic=g, **flags)
            success = []
            for side, lists in choices.items():
                result = {}
                for method, ids in lists.items():
                    ok = [j for j in ids if j in hits]
                    result[method] = int(bool(ok))
                    result[method + '_ids'] = '|'.join(ids)
                    result[method + '_hits'] = '|'.join(ok)
                decisions[k + (side,)] = result
                success.append(result['base'])
            p, c = success
            turnover = len(set(P) - set(C))
            moved = bool(active & (set(P) ^ set(C)))
            check = [p != c, p, c, turnover, moved, bool(hits), changed, unique, clear]
            assert list(map(int, edge[k][2:])) == list(map(int, check)), k
            if eligible:
                cases[k] = dict(zip(chem_names + edge_names,
                                    map(float, chem[k][:-2] + edge[k])))
                cases[k].update(splits[k], same_key=same_key)
        assert sum(len(v) for v in assays.values()) == sum(k[0] == s for k in scaffold)
        assert sum(v[0] <= 1000 for a in assays.values() for v in a.values()) == sum(
            k[0] == s for k in splits)
        targets.update(accession.values())
        prior.update(typed)
        generic.update(coarse)
    assert scaffold and used
    assert len(decisions) == 2 * len(splits) and splits.keys() == chem.keys() == edge.keys()
    for row in records('transfer/cohorts.csv.gz'):
        k = key(row)
        for name, expected in splits.pop(k).items():
            assert row[name] == str(expected), (k, name, row[name], expected)
    assert not splits
    remaining = set(decisions)
    for row in records('policy/lists.csv.gz'):
        k = key(row) + (row['side'],)
        remaining.remove(k)
        assert int(row['eligible']) == int(k[:3] in cases)
        for name, val in decisions[k].items():
            assert row[name] == str(val), (k, name, row[name], val)
    assert not remaining
    print('Matched records, query flags and paired starts:', len(scaffold), len(chem), len(decisions))
    return cases, decisions


def rank_and_chemistry(cases, decisions):
    centers = indexed('chem/centres.csv.gz', ['centre', 'fused_pair'])
    shifts = indexed('chem/features.csv.gz', ['hshift', 'same_key'])
    expected = set()
    for k, row in cases.items():
        row['centre'], row['pair'] = centers[k]
        row['hshift'], same = shifts[k]
        assert int(same) == row['same_key']
        for side in 'PC':
            expected.add(k + (side,))
    losses = Counter()
    for r in records('edge/lists.csv.gz'):
        if int(r['unique_first']) == 0:
            continue
        k = key(r) + (r['side'],)
        expected.remove(k)
        d = decisions[k]
        base, hybrid = d['base_ids'].split('|'), d['hybrid_ids'].split('|')
        rank = 1 + base.index(d['base_hits'].split('|')[0]) if d['base'] else 0
        assert int(r['first_hit_rank']) == rank
        assert int(r['n_sub']) == len(set(hybrid) - set(base))
        assert int(r['delta']) == d['hybrid'] - d['base']
        if d['base'] and not d['hybrid']:
            assert rank in (9, 10)
            losses[rank] += 1
    assert not expected
    print('First successful rank in 8+2 losses:', dict(sorted(losses.items())))
    for r in records('chem/classes.csv'):
        g = {k: v for k, v in cases.items() if k[0] == r['series'] and
             all(not r[f] or r[f] == v[f] for f in ('hshift', 'centre'))}
        switched = {k: v for k, v in g.items() if v['switch']}
        fields = dict(queries=len(g), panels=len({k[1] for k in g}),
                      scaffolds=len({v['scaffold'] for v in g.values()}),
                      generic=len({v['generic'] for v in g.values()}),
                      same_key=sum(v['same_key'] for v in g.values()),
                      changes=sum(v['active_change'] for v in g.values()),
                      switches=len(switched), switch_panels=len({k[1] for k in switched}),
                      switch_scaffolds=len({v['scaffold'] for v in switched.values()}),
                      switch_generic=len({v['generic'] for v in switched.values()}),
                      P_only=sum(v['hit_p'] > v['hit_c'] for v in g.values()),
                      C_only=sum(v['hit_p'] < v['hit_c'] for v in g.values()))
        assert all(int(r[f]) == value for f, value in fields.items()), (r, fields)
    matched = {k for k, v in cases.items() if v['pair'] == '1'}
    for r in records('chem/local_pair.csv'):
        ids = {k for k in matched if k[:2] == (r['series'], r['assay'])}
        matched -= ids
        assert int(r['informative']) == len(ids)
        assert int(r['switches']) == sum(cases[k]['switch'] for k in ids)
        assert int(r['switches_without_cutoff_tie']) == sum(
            cases[k]['switch'] * cases[k]['clear10'] for k in ids)
    assert not matched
    print('Matched chemistry class and local motif counts.')


def compare(cases, decisions):
    saved = {r['series']: r for r in records('policy/summary.csv') if r['cohort'] == 'primary'}
    subsets = {(r['series'], r['subset'], r['method'], r['reference']): r
               for r in records('transfer/policy_subsets.csv')}
    for series in ORDER:
        group = {k: v for k, v in cases.items() if k[0] == series}
        for split in ['all'] if series in TRAIN else ['all', 'novel', 'strict', 'panel_new', 'clean']:
            ids = [k for k, v in group.items() if split == 'all' or v[split]]
            if not ids:
                continue
            starts = [decisions[k + (direction,)] for k in ids for direction in 'PC']
            hits = {m: sum(r[m] for r in starts) for m in METHODS}
            panels = len({k[1] for k in ids})
            if split == 'all':
                for field, value in dict(queries=len(ids), lists=len(starts), panels=panels, **hits).items():
                    assert int(saved[series][field]) == value
            parts = []
            for method, ref in PAIRS:
                g = sum(r[method] > r[ref] for r in starts)
                l = sum(r[method] < r[ref] for r in starts)
                parts.append(f'+{g}/-{l}')
                if split == 'all':
                    for label, value in [('gain', g), ('loss', l)]:
                        assert int(saved[series][f'{method}_vs_{ref}_{label}']) == value
                if series not in TRAIN:
                    row = subsets[series, split, method, ref]
                    for field, value in dict(queries=len(ids), lists=len(starts), panels=panels,
                                             start=hits[ref], end=hits[method], gains=g, losses=l).items():
                        assert int(row[field]) == value, (series, split, field)
            print(series, split, len(ids), 'queries,', len(starts), 'lists, B/A/H hits',
                  '/'.join(str(hits[m]) for m in METHODS), 'A-B H-B A-H', *parts)


def auc(group, field):
    # Pair concordance with ties contributing one half.
    pos = [r[field] for r in group if r['switch']]
    neg = [r[field] for r in group if not r['switch']]
    if pos and neg:
        return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def models(cases):
    tr = [v for k, v in cases.items() if k[0] in TRAIN]
    test = {k: v for k, v in cases.items() if k[0] not in TRAIN}
    coef = defaultdict(list)
    for row in records('transfer/coefficients.csv'):
        if row['selection'] == 'primary':
            assert row['outcome'] == 'switch'
            assert int(row['n']) == len(tr) and int(row['events']) == sum(v['switch'] for v in tr)
            coef[row['model']].append(row)
    assert set(coef) == {'chemistry', 'boundary', 'combined'}
    assert tr and test and len(tr) + len(test) == len(cases)
    print('ChEMBL training:', len(tr), 'queries,', int(sum(v['switch'] for v in tr)), 'events.')
    for model, rows in coef.items():
        terms = []
        intercept = float(rows[0]['intercept'])
        for r in rows:
            f = r['feature']
            values = [v[f] for v in tr]
            mu = math.fsum(values) / len(tr)
            sd = math.sqrt(math.fsum((x - mu)**2 for x in values) / len(tr))
            assert abs(mu - float(r['mean'])) < 1e-7
            assert abs(sd - float(r['scale'])) < 1e-7
            terms.append((f, mu, sd, float(r['slope'])))
        residuals = []
        for v in tr + list(test.values()):
            x = [(v[f] - mu) / sd for f, mu, sd, _ in terms]
            z = intercept + sum(value * term[-1] for value, term in zip(x, terms))
            v[model] = 1.0 / (1.0 + math.exp(-z))
            residuals.append((v[model] - v['switch'], x))
        # Verify first-order conditions of the convex penalized training objective.
        residuals = residuals[:len(tr)]
        grad = [sum(delta for delta, x in residuals)]
        for j, term in enumerate(terms):
            grad.append(term[-1] + sum(delta * x[j] for delta, x in residuals))
        assert max(map(abs, grad)) < 1e-4, (model, grad)
    unseen = set(test)
    for r in records('transfer/scores.csv'):
        if r['selection'] == 'primary':
            k = key(r)
            unseen.remove(k)
            for m in coef:
                assert abs(test[k][m] - float(r[m])) < 1e-7, (m, k)
    assert not unseen
    saved = {(r['series'], r['split'], r['model']): r for r in records('transfer/evaluation.csv')
             if r['selection'] == 'primary'}
    for series in ORDER[2:]:
        for split in ['all', 'novel', 'panel_new', 'clean'] + (['strict'] if series == 'patent' else []):
            g = {k: v for k, v in test.items() if k[0] == series and (split == 'all' or v[split])}
            if not g:
                continue
            counts = dict(n=len(g), events=int(sum(v['switch'] for v in g.values())),
                          panels=len({k[1] for k in g}),
                          positive_panels=len({k[1] for k, v in g.items() if v['switch']}),
                          scaffolds=len({v['scaffold'] for v in g.values()}),
                          targets=len({v['accession'] for v in g.values()}))
            report = []
            for m in list(coef) + ['turnover']:
                row = saved[series, split, m]
                assert all(int(row[f]) == val for f, val in counts.items())
                a = auc(g.values(), m)
                if a is None:
                    assert not row['auc']
                else:
                    assert abs(a - float(row['auc'])) < 1e-7, (series, split, m, a, row['auc'])
                if m != 'turnover':
                    brier = sum((v[m] - v['switch'])**2 for v in g.values()) / len(g)
                    assert abs(brier - float(row['brier'])) < 1e-7
                report.append(f'{m}={a:.4f}' if a is not None else f'{m}=NA')
            print(series, split, counts['events'], '/', counts['n'], 'switches,',
                  counts['positive_panels'], '/', counts['panels'], 'positive panels, AUROC', *report)


if __name__ == '__main__':
    cases, decisions = rebuild()
    rank_and_chemistry(cases, decisions)
    compare(cases, decisions)
    models(cases)
    print('All audit checks passed.')
