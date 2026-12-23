# Chemical context, ranking boundaries and shortlist decisions

This directory contains the study authors' numerical analysis scripts adapted from Additional file 8. They run offline against separately supplied archives. The inputs include existing registrations, rankings and decisions. This analysis starts after data curation and encoder inference.

## Run in a working copy

Copy this directory with its subdirectories to a new writable location outside the source checkout. Open a terminal in the copy. Keep the original ZIP files together in a different directory. Replace DATA with the path to that directory.

```sh
python -B replay.py DATA
```

The default command recomputes numerical tables, writes them alongside the scripts and runs independent checks. A repeated run replaces previously generated tables in this copy. Keep output files private unless their data licences permit redistribution. For an existing set of numerical outputs, run only the independent checks with the following command.

```sh
python -B replay.py DATA --verify-only
```

Use CPython 3.12 with RDKit 2026.03.3, NumPy 1.26.4, pandas 2.3.3, SciPy 1.17.1 and scikit-learn 1.8.0 to match the archived analysis environment. Verification alone uses the Python standard library. Enable assertions and leave `PYTHONOPTIMIZE` unset. The runner sets `SUBMISSION` to the absolute input directory for child processes. Set `NWORKERS` to a positive integer to change the chemistry worker count from six. The analysis uses CPU calculations and needs no model downloads, graphics packages or commercial drawing software.

## External inputs

Keep these filenames and their internal directory structure intact. The scripts only read the required members. They do not execute source files inside the archives.

| Archive | Inputs used |
| --- | --- |
| `Additional_file_2.zip` | Initial and additional structure tables in `results/` and `results/repeat/`, plus assay accessions, patent structures and query rankings in `external/evidence/` |
| `Additional_file_4.zip` | Paired encoder queries in `run/`, and chemical annotations and fixed list decisions in `decision/run/` |
| `Additional_file_6.zip` | Held-out and extension structures, panel records, rankings, query tables and list decisions in `R10_work/` and `R11_work/`, including validation metadata and the case source record check |
| `Additional_file_8.zip` | Fixed analysis parameters, selected examples, manual annotations and policy plan verification described below |

The runner uses the original archives independently of the other code directories in this repository. It cannot infer the archives from a fresh checkout or automatically use a working tree of upstream outputs. Verification alone needs archives 2 and 6 plus existing local chemistry, edge, policy and transfer tables.

The following inputs come from archive 8. Their use preserves the original retrospective choices. They are not independent discoveries by the replay.

- `chem/local_pair.csv` supplies the paired SMARTS patterns. The code checks hydrogen movement and recomputes the motif summaries.
- `edge/case_candidates.csv` supplies the selected series and query keys. `case/checks.json` identifies the case assay and query. The scripts recalculate the corresponding rankings and lists.
- `policy/patent_screen.csv` supplies the manual review labels, target names, source locations and panel keys. The code checks the distinct-value rule and recomputes exclusion outcomes. It performs no new review of patent documents.
- `policy/plan.md` and its entry in `SHA256SUMS.txt` support an internal integrity check. `transfer/README.md` supplies the accession omitted by the `no_main` sensitivity analysis. Changes to these files can break replay.

## Execution order

1. `chem/features.py`, `chem/contexts.py` and `chem/summarise.py` calculate scaffold labels, movement of hydrogen atoms, local motif counts and within-assay contrasts.
2. `edge/run.py` and `edge/stats.py` reconstruct the ECFP4 rankings and the two-place exchange. They check agreement with archived rankings and produce summaries of competition near the cutoff.
3. `policy/policy.py`, `policy/strict.py`, `policy/source_audit.py` and `policy/ties.py` evaluate the starting, fixed and adaptive shortlists, then test threshold definitions, panel exclusions and tie order.
4. `transfer/proximity.py` and `transfer/transport.py` use the reconstructed features and the panel review to fit risk scores on the ChEMBL series and evaluate them on patent series. `transfer/policy_subsets.py` and `transfer/retention.py` compare decisions on matching subsets and track the best recorded values.
5. `resolution/resolution.py` recalculates sensitivity to assay reporting resolution with archived encoder outputs. `case/audit.py` checks the selected case numerically against the source records and list choices.
6. `audit/verify.py` independently reconstructs list choices, scaffold exclusions and selected performance metrics. It relies on stored descriptors, rank features and archived rankings. It does not independently regenerate molecular graphs, bootstrap intervals or all secondary tables.

## Optional figure

Run the following command in the same working copy after numerical replay.

```sh
python -B report/figure12.py
```

This script uses Matplotlib 3.10.8 and Pillow 11.3.0 in addition to NumPy and pandas. It reads `edge/lists.csv.gz`, `chem/markers.csv`, and the `scores.csv`, `evaluation.csv` and `policy_subsets.csv` tables in `transfer/`. It computes the rescued and missed list counts and positions from the selected records. The figure and preview are generated locally under `report/` and replaced on reruns. Font availability and rendering versions may affect appearance. The case drawing, commercial drawing integration and document layout are excluded.

## Adaptations and limits

This version replaces embedded record identifiers, expected numerical totals and result-specific checks with external selectors and internal consistency tests. The case log now records computed rank changes and stereo flags. It omits artwork checks and the original narrative. The runner excludes figure production and document assembly. Input archive schemas, tie conventions and chemical standardization remain specific to the study. Results can depend on RDKit and numerical library versions. The two search directions are paired within each query. The analyses measure retrospective disagreements in the presence of recorded activity information and do not validate prospective screening performance.

An offline replay using the archived inputs and the software versions above completed the numerical workflow and independent checks. The CSV and compressed CSV files and policy provenance file matched the archive byte for byte. The numerical fields retained in the redesigned case log were also checked. RDKit reported kekulization messages during feature and context processing. The molecular consistency checks passed, and the chemistry tables matched the archived versions. The optional plotting command was tested separately.

The repository MIT licence covers the authors' code. External archives and generated tables have separate terms. Retain source attribution and check the accompanying notices before sharing any outputs, including the ChEMBL CC BY-SA 3.0 and BindingDB CC BY 4.0 conditions.
