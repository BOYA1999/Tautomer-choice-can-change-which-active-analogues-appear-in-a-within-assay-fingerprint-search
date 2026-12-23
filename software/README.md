# Tautomer Review 0.1.0

Compare two query drawings against one fixed ECFP4 library using RDKit. Run locally without weights, network calls or study archives. The library reports membership, rankings and measured outcomes when concentrations are available. It does not predict activity.

## Run from source

Start in a disposable copy of this directory. Use a Python environment with RDKit already available. The recorded environment is CPython 3.12.0 with RDKit 2026.3.3. The original packaging metadata advertises Python 3.10 or later and RDKit 2026.3.3 or later. Other combinations were not checked here.

In PowerShell set `$env:PYTHONPATH = (Resolve-Path ./src).Path`. In a POSIX shell use `export PYTHONPATH="$PWD/src"`. Then run the following commands.

```sh
python -B -m tautomer_review --version
python -B -m unittest discover -s tests
python -B -m tautomer_review --demo
python -B -m tautomer_review --help
```

The packaged demo.csv is a fictional unit-test fixture also used by the demo command. It contains no study measurements. Unit tests use temporary files. The CLI writes JSON to standard output unless a new destination is supplied. Use a separate private work folder for any output.

For an optional installation in a separate environment, use `python -m pip install .` from this source copy. The original build backend requires setuptools 77 or later. This creates the `tautomer-review` console command. A build can fetch missing dependencies. For offline use, prefer the source commands above with existing dependencies.

## One panel per file

Use UTF-8 CSV or TSV with columns `id`, `smiles` and optional `nm`. SDF input uses the id property or title, plus optional nm. Use distinct registration IDs. Keep assay, endpoint and concentration units consistent. A smaller concentration must mean greater potency. Leave unknown values blank. Do not turn ranges, inequalities or percentages into point measurements. SDF conversion can alter the original drawing.

```sh
python -B -m tautomer_review panel.csv --query Q --html report.html --output report.json
python -B -m tautomer_review panel.csv --all --summary summary.csv --output batch.jsonl
python -B -m tautomer_review panel.csv --query Q --reverse-ties
```

Replace Q with a registration ID. The default review size is ten, the exchange budget is at most two places, and the default activity and improvement thresholds are 1000 nM and tenfold. The batch command includes inactive registrations. The study checks select queries separately. Reports can disclose structures and concentrations. Keep them private.

```python
from tautomer_review import ReviewIndex, read_compounds
index = ReviewIndex(read_compounds("panel.csv"))
review = index.review("Q")
print(review["parent_only"], review["canonical_only"])
```

## Optional study checks

DATA is the directory holding unmodified R14 archives. Check their identity as described in the repository README. The historical filename validate_r13.py is retained because R14 reused the earlier analysis. The first command uses prepared structures from archives 2 and 6, then compares ordered lists and flags to archive 8. The second uses the original SMILES in 2 and 6 and checks molecular identifiers, fingerprints and exclusions. Each emits a separate JSON report. Supply `--output NEW_FILE` to save it.

```sh
python -B validation/validate_r13.py DATA
python -B validation/validate_preparation.py DATA --jobs 4
```

The validators derive cohort sizes from external tables. They do not contain archived outcome totals. SMILES serialization can differ after removal of atom maps, particularly index zero. Inspect text and partition diagnostics even when molecular and exclusion checks pass. The software runtime and fictional fixture match the archived package. Documentation, distribution inclusion rules and optional study checks have been adapted. A new wheel built here has different documentation and metadata. See LICENSE for the original code terms.
