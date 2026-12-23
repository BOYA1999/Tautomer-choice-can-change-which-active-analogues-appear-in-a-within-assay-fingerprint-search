"""Replay AF6 in a fresh, private work tree using allowlisted R14 archive inputs."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile


SOURCE = Path(__file__).resolve().parent
DIGEST = {
    2: "f30d2938a200f226881219c3220da6bb96b3d2f70b1df03341eb6605d9ade568",
    4: "03a3defe54281a3337e6feaef8f758bac93fd8293b4e73d802267b4b4c18682b",
    6: "94bb3edfd8cab772db5ce683dd0b48bbc85ff645910fbc124b5755cb8ae0a3ac",
}
SCENARIOS = ("R10_work/metrics/run", "R10_work/metrics/dedup", "R11_work/extension/run")


def inputs(args):
    af2 = ["external/evidence/" + name for name in (
        "prior_accessions.csv", "initial_rankings.csv.gz", "additional_rankings.csv.gz",
        "patent_rankings.csv.gz", "panel_descriptors.csv", "patent_structures.csv.gz",
    )]
    af2 += [f"results/{prefix}{name}.csv" for prefix in ("", "repeat/")
            for name in ("structures", "assay_selection")]
    af4 = ["run/queries.csv.gz", "run/top10.npz"]
    af6 = [f"{directory}/{name}" for directory in SCENARIOS
           for name in ("records.csv", "queries.csv.gz", "rankings.csv.gz", "lists.csv.gz", "top20.npz")]
    if not args.chemistry:
        af6 += [f"{directory}/chemistry.csv.gz" for directory in SCENARIOS[:2]]
    af6 += ["R10_work/output/patent_structures.csv.gz", "R10_work/output/panel_descriptors.csv",
            "R11_work/features/accessions.csv", "R11_work/features/go_annotations.csv",
            "R11_work/features/pfam_domains.csv", "R11_work/features/protein_classes.csv",
            "R11_work/homology/sequence_pairs.csv"]
    af6 += ["R11_work/structures/" + name for name in (
        "targets.csv", "representatives.csv", "reference_sequences.csv", "screened_pdb.csv",
        "traces.json.gz", "pairs.csv", "within_accession.csv", "reversed_similar.csv", "alternate_pairs.csv",
    )]
    if args.dec:
        af6 += ["R10_work/output/selected_rows.csv.gz", "R10_work/provenance/DGAT2_Table1.csv",
                "R10_work/provenance/NLRP3_Table3.csv"]
    else:
        af6.append("R10_work/provenance/NLRP3_check.csv")
    return {2: af2, 4: af4, 6: af6}


def run(args):
    work = args.work.resolve()
    if work.is_relative_to(SOURCE.parent) or work.is_relative_to(args.archives.resolve()):
        raise ValueError("Use a new private directory outside the source repository and archive folder.")
    if work.exists():
        raise FileExistsError("Work directory must not exist. Use a fresh location.")
    for number in DIGEST:
        with (args.archives / f"Additional_file_{number}.zip").open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != DIGEST[number]:
                raise ValueError(f"Expected unmodified R14 Additional_file_{number}.zip")
    work.mkdir(parents=True, exist_ok=False)
    project = work / "af6"
    for source in sorted(SOURCE.glob("R1[01]_work/*/*.py")):
        if source.is_symlink() or not source.resolve().is_relative_to(SOURCE):
            raise ValueError("Unexpected link in the source tree.")
        destination = project / source.relative_to(SOURCE)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    for number, names in inputs(args).items():
        with ZipFile(args.archives / f"Additional_file_{number}.zip") as archive:
            for name in names:
                destination = work / f"af{number}" / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as src, destination.open("xb") as sink:
                    shutil.copyfileobj(src, sink)
    env = dict(os.environ, AF2=str(work / "af2"), AF4=str(work / "af4"),
               EXT=str(project / "R10_work"), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               HF_HUB_OFFLINE="1", MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "mpl-cache"))
    env.pop("PYTHONOPTIMIZE", None)

    def call(script, *options):
        print("Running", script, flush=True)
        subprocess.run([sys.executable, "-B", script, *options], cwd=project, env=env, check=True)

    if args.dec:
        for assay in ("dgat2", "nlrp3"):
            call(f"R10_work/provenance/check_{assay}.py", "--raw-dir", str(args.dec.resolve()))
    for directory in SCENARIOS:
        call("R10_work/metrics/validate.py", "--out", directory)
        call("R10_work/metrics/ties.py", "--out", directory)
        if args.chemistry:
            call("R10_work/metrics/chemistry.py", "--out", directory)
    for script in ("summarise", "paired_checks", "anchor"):
        call(f"R10_work/code/{script}.py")
    for script in ("structures/summarise", "validation/panels", "validation/related",
                   "validation/chemical", "check/verify"):
        call(f"R11_work/{script}.py")
    if args.fingerprints:
        call("R10_work/metrics/evaluate.py", "prepare", "--input", "R10_work/output/patent_structures.csv.gz",
             "--out", "fp", "--jobs", "1")
        call("R10_work/metrics/evaluate.py", "run", "--out", "fp", "--jobs", "1")
        for script in ("validate", "ties"):
            call(f"R10_work/metrics/{script}.py", "--out", "fp")
    if args.figures:
        for script in ("R10_work/code/figure.py", "R11_work/validation/figure11.py",
                       "R11_work/overlay/render.py"):
            call(script)
    print("Private replay finished in", work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True, help="Folder containing original AF2, AF4 and AF6 ZIPs")
    parser.add_argument("--work", type=Path, required=True, help="New directory outside the repository")
    parser.add_argument("--dec", type=Path, help="Cross-check the two patent tables against December BindingDB archives")
    parser.add_argument("--chemistry", action="store_true", help="Recompute chemical checks instead of using saved annotations")
    parser.add_argument("--fingerprints", action="store_true", help="Rerank prepared R10 structures by fingerprint in af6/fp")
    parser.add_argument("--figures", action="store_true", help="Render the three optional figures")
    run(parser.parse_args())
