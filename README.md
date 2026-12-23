# Tautomer Review and R14 analysis code

This repository contains the Tautomer Review 0.1.0 source and study-specific Python analyses for comparing analogue shortlists under alternative query drawings. AF numbers identify the associated external archives. R10 and R11 inside AF6 are analysis-stage names. R14 identifies the study snapshot.

## Start without study data

Use CPython 3.12 and the matching RDKit environment. Work from a local copy of the repository. From the repository root in PowerShell run the following commands.

```powershell
$env:PYTHONPATH = (Resolve-Path ./software/src).Path
python -B -m tautomer_review --version
python -B -m unittest discover -s software/tests
python -B -m tautomer_review --demo
```

In a POSIX shell use `export PYTHONPATH="$PWD/software/src"` instead of the PowerShell assignment. Both paths run directly from source. The sole CSV is the original fictional software fixture. For input formats, limitations and examples see [software](software/README.md). See [dependencies](DEPENDENCIES.md) for installation options, versions, providers and licensing notes.

## Study replay

Obtain the authorized, unchanged external archives separately. Keep them compressed together in a private directory called DATA in these examples. Current public access to the exact archives is unconfirmed. A new checkout cannot regenerate all study inputs. Do not substitute similarly named source tables or newer database releases. Before any study run, verify the files for the selected module.

```sh
python -B check_inputs.py DATA 2 4 6 8
```

Replace DATA with the directory and change the numbers to the required subset. Add `--models MODELS` to check the local model tree. The preflight uses only Python's standard library. A matching file hash checks identity against the study snapshot. It cannot establish provenance, licensing rights or trust in external code.

| Directory | Starting material | Scope and entry point |
| --- | --- | --- |
| [software](software/README.md) | Only RDKit for ordinary use. Archives 2, 6 and 8 for study verification | CLI, Python API, synthetic tests, raw structure and ordered-list checks |
| [af2](af2/README.md) | Archive 2 or separately obtained source releases | Controlled benchmark, assay searches, patent comparison, retrieval and sensitivity. Start with prepare_inputs.py in a disposable copy |
| [af4](af4/README.md) | Archive 4 for stats. Archives 2 and 4 for checks and inference | Frozen encoders, rank comparisons and review budgets. Use replay.py with an external work directory |
| [af6](af6/README.md) | Archives 2, 4 and 6. Separate source databases and models for selected optional analyses | Patent holdouts, additional panels, chemical checks and protein comparisons. Start with replay.py |
| [af8](af8/README.md) | Archives 2, 4, 6 and 8 | Chemical context, boundaries, transfer, policy and potency sensitivity. Run replay.py in a disposable copy |
| [af10](af10/README.md) | Archive 2 and local software. Archive 8 for cross-checks | Regenerate the single-assay report with replay_case.py and numerical summaries with check_case.py |

Leave Python assertions enabled. Use a separate private directory for every analysis. AF2 and AF8 write beside their scripts, so copy each whole module before running it. Other scripts may also replace files in their work trees. Never place raw data, weights, local configurations, outputs or caches inside the checkout intended for distribution. The ignore file is a secondary safeguard.

The modules reproduce different stages. Some require archived source selections, rankings, human annotations or externally generated structures. The full encoder check also uses archived reference arrays. There is no automatic hand-off from regenerated AF2 files to every later module. The optional AF6 encoder branch validates and imports two unmodified study scripts from the separate original AF4. See the module instructions before running it. Code for the analytical plots is separate from the plot files. Manuscripts, editorial materials, result tables, graphics, proprietary drawing components, pretrained weights and third-party source are excluded. Figure 13 composition and the graphical abstract are outside this source release.

## Source and licence

The authors' original code is under the MIT terms in [LICENSE](LICENSE). The release carries the original copyright notice. The study's original code licence statement is the basis for AF6, whose top level has no separate licence file. This licence does not grant rights in external data, third-party software, models or artwork. See [scope and third-party terms](DEPENDENCIES.md).

The software runtime, build metadata and synthetic tests match the 0.1.0 source distribution. Source packaging rules, documentation and optional validation scripts were adapted. Analysis scripts are based on the R14 archives. This copy includes new input and replay helpers, separates external references from source and replaces fixed study totals with checks computed from input data. The changes affect validation and packaging. Keep the original archive checks when verifying the specific study population.
