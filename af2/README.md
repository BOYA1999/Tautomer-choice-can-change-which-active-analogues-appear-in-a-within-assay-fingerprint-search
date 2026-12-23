# Fingerprint, assay and patent retrieval

These scripts reproduce the numerical analyses in the R14 Additional file 2 source tree, including the controlled benchmark nested in that archive. Use a **fresh, disposable copy** of this directory outside the public repository for each run. All commands below start in that copy of `af2/`. Keep source archives elsewhere. Replace the uppercase path arguments with local paths. All analysis steps write beside the scripts and can replace existing outputs.

Use Python 3.12 with assertions enabled and the root dependency list. This module uses RDKit 2026.3.3, NumPy 1.26.4, pandas 2.3.3, SciPy 1.17.1, numba 0.65.1, psutil 7.2.2 and threadpoolctl 3.6.0. Use a compatible llvmlite build through numba. RDKit preparation and NumPy tie handling can change across releases. No model weights or graphical applications are needed here.

## Replay from previously prepared inputs

Supply an authorized, unmodified R14 `Additional_file_2.zip`. No study data are included. The helper checks the exact archive SHA-256 recorded in the R14 companion code and reads a fixed list of members. Recompressed or revised archives will fail this check. No code from the input archive is executed.

```sh
python -B prepare_inputs.py --archive DATA/Additional_file_2.zip --prepared
python -B run_replay.py --prepared
```

This path uses existing assay panels and structures. It recomputes ECFP4 rankings, checks the attribution of changed neighbours, and estimates panel-level uncertainty and the effect of a fixed review budget. To also repeat ChEMBL structure preparation from selected measurements, use a separate fresh work copy and omit `--prepared` in both commands. In that case `run_replay.py --jobs 4` controls parallel preparation. Patent structures still come from the archive. Continue either route with the common steps below.

### Common steps after ChEMBL replay and patent preparation

```sh
python -B external/05_rank.py .
python -B external/06_stats.py
python -B external/08_independent.py
python -B sensitivity.py
python -B code/14_parent_controls.py --write
python -B patent_intervals.py
```

The independent patent check reconstructs rankings from integer bit counts. The remaining commands calculate sensitivity to eligibility, threshold, list length, control edits and panel omission. Do not run Python with `-O`. Many consistency checks use assertions.

| Working location | Inputs or products |
| --- | --- |
| `inputs/` | Nested `benchmark.zip`, `atom_order.npz`, `variants.npz` and `index.xz`. The short route depends on benchmark intermediates and summaries already present in the nested archive. |
| `results/` and `results/repeat/` | `assay_selection.csv`, `measurements.csv` and `structures.csv` feed the two ChEMBL series. Outputs include `retrieval.csv.gz`, `rank_check.csv.gz` and `budget_pairs.csv.gz`. |
| `external/evidence/` | `patent_structures.csv.gz`, `selected_rows.csv.gz`, `panel_descriptors.csv`, `prior_accessions.csv`, `patent_ids.csv`, `archive_sources.json` and `ChEMBL37.sha256`. The ranking step writes `initial_rankings.csv.gz`, `additional_rankings.csv.gz` and `patent_rankings.csv.gz`. |
| `sensitivity/` | Derived sensitivity estimates and parent-preparation checks. |

Use the absolute path to the working copy as `AF2` where another module expects a directory. Where an analysis checks the **original ZIP** it still requires that separate archive. A regenerated tree or a newly packed archive will not satisfy that identity check.

## Reconstruction from public source releases

The following route is computationally intensive and has not been verified end to end in this release preparation. Use separate writable storage for the database and generated matrices. Some benchmark steps set pools of up to 28 workers and hold multiple large arrays in memory. Step 36 requires process CPU affinity support, and timings vary by machine. Steps 35, 37 and 40 deserialize NumPy object arrays. Use only arrays created in your own trusted run of steps 14 and 15.

1. Obtain the original [MOSES dataset](https://github.com/molecularsets/moses/tree/master/data) derived from [ZINC](https://zinc15.docking.org/) and the [ChEMBL 37 release](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/). Place `dataset_v1.csv` as `benchmark/data/moses_dataset_v1.csv` and `chembl_37_chemreps.txt.gz` as `benchmark/data/chembl_37_chemreps.txt.gz`. Create `benchmark/data/` first. Keep the extracted SQLite database `chembl_37.db` at the path denoted below by `DATABASE`. Check the rights and attribution requirements of each provider, including [ChEMBL terms](https://www.ebi.ac.uk/chembl/). The archive identifies ChEMBL-derived data as CC BY-SA 3.0.
2. Obtain the October 2026 monthly TSV archives from [BindingDB](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp). Put `BindingDB_All_202610_tsv.zip`, `BindingDB_rsid_eaids_202610_tsv.zip` and `BindingDB_Assays_202610_tsv.zip` together at `SOURCE`. The study used BindingDB-curated US patent records under CC BY 4.0. See the [BindingDB source paper](https://doi.org/10.1093/nar/gkae1075). Exact historical release availability and third-party redistribution rights have not been independently verified here. Do not substitute a different monthly release silently.
3. Run the benchmark in order. Despite its historical filename, the first script only checks local file digests. It does not download files.

```sh
python -B benchmark/code/06_download_inputs.py
python -B benchmark/code/11_build_library.py
python -B benchmark/code/12b_subset.py
python -B benchmark/code/13_fp.py
python -B benchmark/code/14a_scaffold.py
python -B benchmark/code/14_study1.py
python -B benchmark/code/15_study2.py
python -B benchmark/code/36_paired_preprocessing.py
python -B benchmark/code/17_chembl_stats.py
python -B benchmark/code/34_chembl_pairs.py
python -B benchmark/code/35_examples.py
python -B benchmark/code/37_index_stress.py
python -B benchmark/code/39_structure_checks.py
python -B benchmark/code/40_neighbours_when_first.py
python -B benchmark/code/41_complete_candidates.py --verify-full
python -B benchmark/code/42_deposited_neighbours.py
python -B benchmark/code/43_matched_preprocessing.py
python -B benchmark/code/44_threshold_coverage.py
python -B benchmark/code/45_drawing_keys.py
python -B benchmark/code/46_cutoff_ties.py
python -B benchmark/code/47_verify_source_rows.py
python -B benchmark/code/16_analysis.py
```

4. Build the local archive needed for attribution, pack the matrices and run cohort selection. The packing script rejects matrices that differ from the supplied benchmark manifest before writing any compact inputs. Always start with an empty inputs directory for a local rebuild. Locally generated matrix digests check internal consistency only. They do not verify agreement with the original matrices. The original selection used a SQLite mirror of the ChEMBL 37 MySQL release. Here the official SQLite file can be supplied directly. Compare selected records independently when changing release format.

```sh
python -B prepare_inputs.py --from-benchmark
python -B pack_fingerprints.py benchmark/data/fp
python -B run_replay.py --db DATABASE --jobs 4
python -B external/01_stream.py SOURCE
python -B external/02_reference.py DATABASE results
python -B prepare_inputs.py --references
python -B external/03_screen.py
python -B external/04_prepare.py . 4
python -B external/07_source_check.py SOURCE
python -B external/11_overlap.py DATABASE results
```

5. Run the common steps above. The reference-copy step makes the release metadata created under `external/intermediate/` available in `external/evidence/`. Keep both directories and all generated data out of source control.

## Scope of the source release

The project code follows the study authors' MIT notice, also present in the nested benchmark. The notice does not license data supplied by other parties. This version retains the sampling parameters, public catalogue identifiers used for case selection or subgroup exclusion, rank conventions, and numerical analyses. It omits publication artwork, manuscript preparation, and checks tied to distributed results. Several fixed totals in assertions were removed or replaced by checks derived from the local inputs. These checks alone cannot certify the original study estimates. The new `prepare_inputs.py` bridges working directories and the two input modes. The two copies of `lib_core.py` follow the original independent script trees.
