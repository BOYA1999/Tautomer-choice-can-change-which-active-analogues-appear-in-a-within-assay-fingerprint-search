"""Console interface. JSON is the interchange format, one record per query."""
from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
import json
from pathlib import Path
import sys

from . import __version__, Compound, ReviewIndex, render_html
from .io import demo_index, read_compounds


def parser():
    p = argparse.ArgumentParser(prog="tautomer-review",
                                description="Compare two ECFP4 shortlists in one local assay panel.")
    p.add_argument('--version', action='version', version=__version__)
    p.add_argument('library', nargs='?', type=Path, help='CSV, TSV or SDF of one assay')
    p.add_argument('--demo', action='store_true', help="run the built-in fictional example")
    g = p.add_mutually_exclusive_group()
    g.add_argument('--query', metavar="ID", help='use a library registration')
    g.add_argument('--all', action='store_true', help='evaluate every ID, including inactive registrations')
    g.add_argument('--smiles', help='use a new external query drawing')
    p.add_argument('--query-id', help='external ID (default EXTERNAL)')
    p.add_argument('--query-nm', help='optional external concentration in nM')
    p.add_argument('-k', '--top', type=int, default=10)
    p.add_argument('--replace', type=int, help='number of final places for fixed exchange (default up to 2)')
    p.add_argument('--fold', type=float, default=10)
    p.add_argument('--active-nm', type=float, default=1000)
    p.add_argument('--reverse-ties', action='store_true')
    p.add_argument('-o', '--output', type=Path, help='JSON for one, JSON Lines for --all')
    p.add_argument('--html', type=Path, help='local single-query report')
    p.add_argument('--summary', type=Path, help='one CSV summary row per query')
    return p


def _summary(r):
    row = {k: r[k] for k in ('query_id', 'version', 'rdkit_version', 'query_nm', 'unique_first',
           'fp_changed', 'size', 'turnover', 'gap_p', 'gap_c', 'near_p', 'near_c', 'active_change',
           'available', 'switch', 'reverse_ties', 'fold', 'active_nm', 'replace', 'hshift')}
    row['demo'] = bool(r.get('demo'))
    if row['query_id'].startswith(('=', '+', '-', '@')):
        row['query_id'] = "'" + row['query_id']
    row['union_size'] = len(r['union'])
    for name, outcome in r['outcomes'].items():
        for key in ['hit', 'best_nm', 'measured_count']:
            row[f'{name}_{key}'] = outcome[key]
    row['warnings'] = ' '.join(r['warnings'])
    return row


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.demo == bool(a.library):
        p.error("Supply one library or --demo")
    if a.demo and (a.all or a.query is not None or a.smiles is not None):
        p.error("--demo uses its own query Q")
    if not (a.all or a.demo or a.query is not None or a.smiles is not None):
        p.error("Choose --query ID, --smiles STRING, or --all")
    if a.all and a.html:
        p.error("Use --html with one query")
    if (a.query_nm is not None or a.query_id is not None) and a.smiles is None:
        p.error("--query-nm and --query-id require --smiles")
    outputs = [x for x in (a.output, a.html, a.summary) if x is not None]
    if len({x.resolve() for x in outputs}) != len(outputs):
        p.error("Use different paths for each output")
    for out in outputs:
        if out.exists():
            p.error(f"Output already exists: {out}. Choose a new filename")
    created = []
    try:
        idx = demo_index() if a.demo else ReviewIndex(read_compounds(a.library))
        if a.smiles is not None:
            queries = (Compound(a.query_id or 'EXTERNAL', a.smiles, a.query_nm),)
        else:
            queries = idx.ids if a.all else ('Q' if a.demo else a.query,)
        with ExitStack() as stack:
            def open_output(path, encoding='utf-8'):
                h = stack.enter_context(path.open('x', encoding=encoding, newline=''))
                created.append(path)
                return h
            js = open_output(a.output) if a.output else None
            ht = open_output(a.html) if a.html else None
            summary = open_output(a.summary, 'utf-8-sig') if a.summary else None
            writer = None
            for query in queries:
                r = idx.review(query, k=a.top, replace=a.replace, fold=a.fold,
                               active_nm=a.active_nm, reverse_ties=a.reverse_ties)
                if a.demo:
                    r['demo'] = True
                    r['warnings'].insert(0, 'Illustrative data only. All concentrations are fictional.')
                if ht:
                    ht.write(render_html(r))
                if summary:
                    row = _summary(r)
                    if not writer:
                        writer = csv.DictWriter(summary, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                if js or not outputs:
                    print(json.dumps(r, allow_nan=False), file=js or sys.stdout)
        return 0
    except (ValueError, KeyError, TypeError, RuntimeError, OSError, csv.Error) as exc:
        for path in created:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        p.exit(2, f"tautomer-review: {exc}\n")

