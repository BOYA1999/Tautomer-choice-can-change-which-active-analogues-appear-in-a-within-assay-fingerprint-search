"""Replay R14 encoder analyses using external inputs in a fresh private workspace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

BASE = Path(__file__).resolve().parent
EXPECTED = {
    2: 'f30d2938a200f226881219c3220da6bb96b3d2f70b1df03341eb6605d9ade568',
    4: '03a3defe54281a3337e6feaef8f758bac93fd8293b4e73d802267b4b4c18682b',
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_members(archive, names, dest):
    """Read only the explicit data members requested by the caller."""
    with zipfile.ZipFile(archive) as z:
        for name in names:
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, path.open('xb') as out:
                shutil.copyfileobj(src, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('check', 'stats', 'full'))
    p.add_argument('data', type=Path, help='directory with original R14 archives')
    p.add_argument('--work', required=True, type=Path, help='new folder outside this repository')
    p.add_argument('--models', type=Path, help='local chem/ and mol/ parent, for full only')
    p.add_argument('--allow-reviewed-model-code', action='store_true',
                   help='load the two externally supplied IBM model modules after review')
    a = p.parse_args()
    if not __debug__:
        p.error('Assertions must be enabled.')
    work = a.work.resolve()
    if work.is_relative_to(BASE.parent) or work.is_relative_to(a.data.resolve()) or work.exists():
        p.error('Specify a new work directory outside both the source and input trees.')
    data = {n: a.data.resolve() / f'Additional_file_{n}.zip' for n in EXPECTED}
    for n in ([4] if a.mode == 'stats' else [2, 4]):
        if not data[n].is_file() or sha(data[n]) != EXPECTED[n]:
            p.error('Missing or different R14 input: ' + data[n].name)
    full = a.mode == 'full'
    if full:
        if not a.allow_reviewed_model_code or not a.models:
            p.error('Review external model files before enabling full inference.')
        files = json.loads((BASE / 'model_files.json').read_text(encoding='utf8'))['model_files']
        for name, digest in files.items():
            if not (a.models / name).is_file() or sha(a.models / name) != digest:
                p.error('Missing or different model file: ' + name)
    work.mkdir(parents=True)
    run = work / 'run'
    reports = work / 'decision' / 'run'
    run.mkdir()
    reports.mkdir(parents=True)
    env = dict(os.environ, R5_ROOT=str(work), PYTHONUTF8='1', HF_HUB_OFFLINE='1',
               HF_HOME=str(work / 'hf'), PYTHONDONTWRITEBYTECODE='1')

    def call(script, *args):
        code = BASE / (script + '.py')
        subprocess.run([sys.executable, '-B', str(code), *map(str, args)],
                       check=True, cwd=work, env=env)

    def follow(script, *args):
        call('decision/code/' + script, *args)

    if a.mode in ('check', 'full'):
        read_members(data[4], ['decision/inputs/top20_eligible.npz', 'decision/inputs/ties.npz'], work)
    raw = ['chemistry.csv.gz', 'edges.csv.gz', 'replacement.csv.gz', 'lists.csv.gz']
    if not full:
        study = ['queries.csv.gz']
        if a.mode == 'check':
            study += ['top10.npz', 'coverage.csv']
        else:
            raw += ['denominators.csv', 'query_transitions.csv']
        read_members(data[4], ['run/' + f for f in study] +
                     ['decision/run/' + f for f in raw], work)
        if a.mode == 'check':
            call('study/check', data[2])
            follow('verify', reports, data[2])
            return
        call('study/analyse')
    else:
        for name, digest in files.items():
            dest = work / 'models' / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(a.models / name, dest)
            if sha(dest) != digest:
                raise ValueError('Model copy changed: ' + name)
        read_members(data[2], ['results/structures.csv', 'results/repeat/structures.csv',
                               'external/evidence/patent_structures.csv.gz'] +
                     [f'external/evidence/{s}_rankings.csv.gz'
                      for s in ('initial', 'additional', 'patent')], work / 'r4')
        for s in ('prepare', 'embed', 'fingerprints', 'rank', 'outcomes', 'analyse', 'details'):
            call('study/' + s)
        call('study/tokenizer_example', '--archive', data[2], '--tokenizer',
             work / 'models/chem/tokenizer.json', '--out', run / 'tokenizer_example.csv')
        call('study/check', data[2])
        follow('tie_ranks', '--cache', work / 'cache', '--input', run)
        follow('decisions', '--cache', work / 'cache', '--input', run, '--archive', data[2], '--out', reports)
        follow('verify', reports, data[2])
        follow('bridge', reports, data[2])
    follow('summarise', reports)
    follow('overlap', reports)
    with zipfile.ZipFile(data[4]) as z:
        if full:
            targets = [f for f in z.namelist() if f.startswith(('run/', 'decision/run/'))
                       and not f.endswith('model_manifest.json')]
        else:
            targets = ['run/cohorts.csv', 'run/contrasts.csv', 'run/first_place.csv']
            targets += [f for f in z.namelist() if f.startswith('decision/run/') and Path(f).name not in raw]
        diff = [s for s in targets if not (work / s).is_file()
                or (work / s).read_bytes() != z.read(s)]
    if diff:
        raise SystemExit('Missing or different output bytes: ' + ', '.join(diff))
    print(f'{len(targets)} recomputed files match the external archive byte for byte.')


if __name__ == '__main__':
    main()
