# Patent and target analyses (AF6)

This directory follows the R10 and R11 analysis stages preserved in R14 Additional file 6. The stage names are part of the file layout. Use the root environment instructions. Core checks require Python 3.12, NumPy, pandas, SciPy, RDKit and Biopython. Matplotlib, Pillow and Biotite are needed for the complete graphics option. Structural reconstruction additionally needs Gemmi. The encoder path uses the AF4 dependencies.

## Replay from separate archives

Run from `af6` in a source copy. Substitute local paths for the uppercase placeholders. Put the three unchanged R14 files `Additional_file_2.zip`, `Additional_file_4.zip` and `Additional_file_6.zip` in `ARCHIVE_DIR`. Supply a fresh output path outside the source tree and archive directory. Archive availability and permission to redistribute data must be checked separately. Repacked files fail the archive check. The script does not download or install anything.

```sh
python -B replay.py --archives ARCHIVE_DIR --work NEW_PRIVATE_DIR --fingerprints
```

The entry point checks archive SHA-256 hashes, copies the analysis scripts into the private work tree and reads only the input members listed in `inputs()`. It runs with assertions enabled. It never copies Python files from the archives. Treat the entire working tree as private because it contains input and derived records. Each new run needs an unused directory.

| Option | Computation and inputs |
| --- | --- |
| Default | Read prepared records, saved query metrics, ordered indices and lists. Recompute ECFP4 lists independently and verify endpoint and hybrid decisions. Recheck cutoff ties, paired summaries and the source-label sensitivity. Use stored chemical checks, panel annotations, sequence pairs and structural alignments for the transfer analysis, resampling and validation. |
| `--fingerprints` | Recompute ECFP4, ECFP6 and MACCS rankings for the main R10 structures, with independent validation in `af6/fp`. This branch runs separately from summaries that require model fields. |
| `--chemistry` | Recompute graph, stereo and reciprocal-enumeration checks on the main, deduplicated and extension records. This can take longer than the other checks. |
| `--dec DEC_DIR` | Verify the two patent tables against the three local December BindingDB ZIPs listed below. By default the source-label sensitivity reads the archived NLRP3 check. |
| `--figures` | Generate the patent and target panels and protein overlay only in the private tree. The original layout assumes the archived study population and local Arial metrics. Missing fonts or different plotting libraries can change layout. |

Files are written beneath `NEW_PRIVATE_DIR/af6`. Inspect `R10_work/metrics/{run,dedup}/validation.json`, `R11_work/extension/run/validation.json`, `R10_work/output`, `R11_work/validation`, `R11_work/check` and `R11_work/structures`. The corresponding graphics are written in `R10_work/figures`, `R11_work/validation` and `R11_work/overlay`.

## Rebuilding from earlier stages

The following commands require additional external material. Work in a **separate writable project copy** because several scripts replace their own outputs. Unless indicated, start commands in `af6`. Use absolute paths for environment variables and replace path placeholders in commands. Keep Python assertions on. The default replay above is sufficient for saved-list checks. Its reduced AF2 and AF4 folders lack some of the source files required below.

1. Obtain the original [BindingDB monthly downloads](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp). Set `OCT` to the directory containing `BindingDB_{All,Assays,rsid_eaids}_202610_tsv.zip` and `DEC` to the directory containing `BindingDB_{Patents,Assays,rsid_eaids}_202612_tsv.zip` (three files in each directory). Compare the SHA-256 hashes with AF6 `R10_work/output/input_checksums.json`. Obtain the [ChEMBL 37 release](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/) in SQLite form for the index, and the MySQL dump for target annotations. Current database snapshots can change panel membership.
2. Set `AF2` to the full AF2 work directory with `code/02_structures.py`, `code/lib_core.py`, `results/{,repeat/}structures.csv`, both assay-selection files and `external/evidence/`. That evidence directory must contain `archive_sources.json`, `patent_ids.csv`, `prior_accessions.csv`, `selected_rows.csv.gz`, `panel_descriptors.csv`, `patent_structures.csv.gz`, and the initial, additional and patent ranking archives. AF2's input helper and ranking scripts can populate these from the original AF2 archive. Run AF2's `external/01_stream.py` and `external/02_reference.py` as described there. Set `OCT_INDEX` to their `external/intermediate` folder with `patent.tsv.gz` and `chembl.blocks`. The R10 scripts create their own `R10_work/intermediate` directory. Set `JOBS` to control the number of structure-preparation workers.
3. Reconstruct R10 in order. The checks on patent tables also require the corresponding manually curated `DGAT2_Table1.csv` and `NLRP3_Table3.csv` inputs from separate AF6 under `R10_work/provenance` (patent US12630528B2, table 1, and US20240287079A1, table 3).

```sh
python -B R10_work/code/extract.py
python -B R10_work/code/registry.py
python -B R10_work/code/cohorts.py
python -B R10_work/code/verify_inputs.py
python -B R10_work/provenance/check_dgat2.py --raw-dir DEC_DIR
python -B R10_work/provenance/check_nlrp3.py --raw-dir DEC_DIR
```

### Encoders and additional panels

`R10_work/models/embed_patents.py` pins exact hashes of `study/embed.py`, `study/prepare.py` and `run/model_manifest.json` from **unmodified original AF4**. For `AF4_ORIGINAL` use a separate trusted extraction of the original AF4 or its matching `R10_work/reference/af4` subset in the external AF6 archive. The edited public source or a regenerated manifest will not pass this check. The original AF4 preparation module is imported for common definitions. The full AF4 archive is needed separately for `run/queries.csv.gz` and `run/top10.npz` in the target comparison.

Obtain checkpoints and associated model definitions from [DeepChem](https://huggingface.co/DeepChem/ChemBERTa-77M-MLM) and [IBM Research](https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct). Follow AF4 instructions for verifying the frozen files. Use a directory named `models` containing `chem` and `mol`. Review the separate terms and the Python modules from the model provider before running inference. The model code and weights are outside this repository. A changed upstream revision can fail the file checks. Exact embedding values may depend on the PyTorch build, device and numerical libraries.

```sh
python -B R10_work/metrics/evaluate.py prepare --input R10_work/output/patent_structures.csv.gz --out R10_work/metrics/run
python -B R10_work/models/embed_patents.py --strings R10_work/metrics/run/strings.csv --af4 AF4_ORIGINAL --models MODEL_PARENT/models --out vectors
python -B R10_work/metrics/evaluate.py run --out R10_work/metrics/run --embeddings vectors
python -B R10_work/metrics/dedup.py --base R10_work/metrics/run --out R10_work/metrics/dedup --embeddings vectors
```

For **each** `RUN_DIR` in `R10_work/metrics/run` and `R10_work/metrics/dedup` run these three checks.

```sh
python -B R10_work/metrics/validate.py --out RUN_DIR
python -B R10_work/metrics/ties.py --out RUN_DIR
python -B R10_work/metrics/chemistry.py --out RUN_DIR
```

The model fields are needed for the pooled summaries. Run `R10_work/code/summarise.py`, `paired_checks.py`, `anchor.py` and optionally `figure.py` from the same code directory using Python. The additional panel screen needs the original October index and the R10 intermediate files and panel screen. The optional stress analysis uses the pinned AF2 `code/lib_core.py` and full R10 rankings. The optional prior-series cross-check needs a complete regenerated AF4 embedding cache.

```sh
python -B R11_work/extension/select_extension.py
python -B R11_work/extension/rerank.py --af4 AF4_ORIGINAL --models MODEL_PARENT/models
python -B R11_work/extension/summarise.py
python -B R10_work/stress/stress.py --input R10_work/output/patent_structures.csv.gz --observed R10_work/metrics/run/rankings.csv.gz --af2 AF2_DIR --af4 AF4_ORIGINAL --models MODEL_PARENT/models --out stress_run
python -B R10_work/metrics/check_r9.py --archives ARCHIVE_DIR --cache AF4_CACHE --out prior_check
```

### Annotations, structures and validation

Set `AF4` to a full AF4 directory including the two run files above. Keep `EXT` at its default `R10_work`. If the earlier panel descriptors are unavailable, `features/build.py` needs the separate AF6 `R11_work/features/requests.csv`. Use verified, trusted SQL dumps only. The builder interprets selected statements locally. The coordinate builder needs the original `targets.csv` and `screened_pdb.csv` in `R11_work/structures` and matching mmCIF files from the [Protein Data Bank](https://www.rcsb.org/). The initial local PDB survey is not reconstructed. Updated deposits can differ. The summary also needs `reference_sequences.csv`. A saved `representatives.csv` and `traces.json.gz` can substitute for running the coordinate builder.

```sh
python -B R11_work/features/capture.py MYSQL_ARCHIVE
python -B R11_work/features/bind.py DEC_DIR/BindingDB_Patents_202612_tsv.zip
python -B R11_work/features/build.py
python -B R11_work/validation/panels.py
python -B R11_work/homology/homology.py 4
python -B R11_work/structures/build_coordinates.py --cif-dir CIF_DIR
python -B R11_work/structures/compare.py --workers 4
python -B R11_work/structures/summarise.py
python -B R11_work/validation/related.py
python -B R11_work/validation/chemical.py
python -B R11_work/check/verify.py
```

## Scope of the source copy

The R14 scripts retain study thresholds, seeds, public assay selectors, archive fingerprints and named sensitivity subsets. The package omits all input records, outcome tables, figure files, document-generation scripts and duplicate reference sources. Fixed outcome and sample-count assertions have been removed or replaced with consistency checks. This reduces the ability of the edited scripts alone to detect a different input population. Use the hash-checked path for the fixed study. The NLRP3 checker omits an illustration-specific example lookup and its output fields. The graph scripts derive row counts and labels from the data. Paths accept sibling analysis folders or explicit overrides.

Local tests used separate working copies. They covered saved-list verification, fingerprint reranking, chemical checks, both patent source checks with the December archives, target comparisons, resampling, structure summaries from stored alignments and the three plots.

A separate offline GPU run started with the archived prepared structures and hash-verified copies of the AF4 reference scripts and model files. It rebuilt R10 vectors, rankings, the duplicate-exclusion analysis and pooled summaries. It also regenerated R11 extension vectors and rankings. For each of those ranking sets, every method's top-20 array matched the archive exactly. The query, ranking and hybrid-list files matched after decompression. The prior-series check passed with a separately rebuilt AF4 vector cache. The DGAT2 simulated-query checks passed for both the full and duplicate-exclusion scenarios.

Full cohort selection from the raw monthly releases, extension source matching and the independent reconstruction of annotations, sequence alignments and PDB comparisons were not run during staging. Availability of the exact external archives remains unconfirmed.
