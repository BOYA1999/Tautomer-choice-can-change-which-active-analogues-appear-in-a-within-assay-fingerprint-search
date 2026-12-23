"""Rebuild the analytical plots using external AF2 and AF4 assets and tokenizer."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile
from replay import EXPECTED, BASE, sha, read_members

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("data", type=Path, help="folder containing the R14 archives")
p.add_argument("--tokenizer", type=Path, required=True, help="original chem/tokenizer.json")
p.add_argument("--work", type=Path, required=True, help="new private working directory")
args = p.parse_args()
work = args.work.resolve()
if work.exists() or work.is_relative_to(BASE.parent) or work.is_relative_to(args.data.resolve()):
    p.error("Use a new directory outside the input and source trees.")
if not __debug__:
    p.error("Assertions must be enabled.")
a, b = (args.data / f"Additional_file_{n}.zip" for n in (2,4))
if sha(a) != EXPECTED[2] or sha(b) != EXPECTED[4]:
    p.error("Use the original R14 AF2 and AF4 archives.")
work.mkdir(parents=True)
for folder in ("code", "schro"):
    shutil.copytree(BASE / "publication" / folder, work / folder,
                    ignore=shutil.ignore_patterns("__pycache__", "art"))
read_members(a, [
    "inputs/benchmark.zip", "results/case_ranking.csv", "results/deposited_checks.csv",
    "results/paired_intervals.csv", "results/controlled_checks.csv", "results/residual_mismatches.csv",
    "external/evidence/KAT5_ranks.csv", "external/evidence/paired_results.csv",
    "external/evidence/patent_structures.csv.gz", "sensitivity/common_inputs.csv",
    "sensitivity/parent_prep_summary.csv",
    *[f"external/evidence/{s}_rankings.csv.gz" for s in ("initial","additional","patent")]],
    work / "af2")
read_members(b, ["run/KAT5_example.csv", "run/contrasts.csv", "run/queries.csv.gz",
                 "run/model_manifest.json", "decision/run/budget.csv", "decision/run/sensitivity.csv",
                 "decision/run/lists.csv.gz", "decision/run/edges.csv.gz"], work / "af4")
with ZipFile(b) as z:
    art = work / "schro" / "art"
    art.mkdir()
    for f in z.namelist():
        if f.startswith("publication/schro/art/") and f.endswith(".pdf"):
            (art / Path(f).name).write_bytes(z.read(f))
for script in ("fig146", "fig23", "fig57", "fig89"):
    extra = ["--tokenizer", str(args.tokenizer.resolve())] if script == "fig89" else []
    subprocess.run([sys.executable, "-B", str(work / "code" / (script + ".py")), *extra],
                   cwd=work, check=True)
