# Single-assay example and aggregate checks

Start in this directory with the local Tautomer Review source importable. In PowerShell use `$env:PYTHONPATH = (Resolve-Path ../software/src).Path`. On a POSIX shell use `export PYTHONPATH="$PWD/../software/src"`. DATA contains the original R14 archives. Use new private output paths.

```sh
python -B replay_case.py DATA --out NEW_CASE --compare
python -B check_case.py DATA --output NEW_CHECKS
```

The first command reads the public query and assay from archive 2, redoes structure preparation and ranking, and generates an HTML report and JSON. The optional --compare reads archive 8 to compare both directions of the base, fixed and adaptive choices. Without --compare, only archive 2 and the software are needed.

The second command needs archives 2 and 8, RDKit, pandas and NumPy. It reconstructs ranks from the curated structures, checks the recorded order, summarizes cohorts and measures gains and losses from the policy rows. Some intervals are read from their corresponding archived summaries. The extension interval is resampled locally. Public record identifiers select the original example. No fixed reference potencies or ordered outcome lists are embedded.

Only the analysis for the example and the supporting checks are retained. The figure 13 composition, graphical abstract, standalone artwork and print exports were excluded because the layouts include transcribed results or require separate assets. The numerical case reports are private outputs. Adapted ChEMBL records remain subject to their original terms.
