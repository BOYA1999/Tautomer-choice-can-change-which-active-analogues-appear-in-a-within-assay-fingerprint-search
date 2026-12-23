"""Connect a local R14 data archive or a local benchmark rebuild to the assay scripts."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
from pathlib import Path
import json
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "f30d2938a200f226881219c3220da6bb96b3d2f70b1df03341eb6605d9ade568"
MEASURED = (
    "inputs/benchmark.zip", "inputs/variants.npz", "inputs/index.xz", "inputs/atom_order.npz",
    "results/assay_selection.csv", "results/measurements.csv",
    "results/repeat/assay_selection.csv", "results/repeat/measurements.csv",
    "external/evidence/patent_structures.csv.gz",
    "external/evidence/selected_rows.csv.gz", "external/evidence/panel_descriptors.csv",
)
PREPARED = ("results/structures.csv", "results/repeat/structures.csv")
REFERENCES = ("patent_ids.csv", "prior_accessions.csv", "archive_sources.json", "ChEMBL37.sha256")
BENCHMARK = (
    "code/lib_core.py", "data/subset_membership.csv", "data/scaffold_ids.npy",
    "results/cross_pairs.csv", "results/cross_background.csv", "results/cross_additional_candidates.csv",
    "results/deposited_neighbours.csv", "results/controlled_drawing_details.csv",
    "results/matched_preprocessing_per_query.csv", "results/paired_preprocessing.csv",
    "results/paired_neighbours.csv", "results/neighbour_thresholds.json",
)


def emit(files):
    destinations = {ROOT / name: data for name, data in files.items()}
    existing = [p for p in destinations if p.exists()]
    if existing:
        raise FileExistsError(f"Use a fresh work copy. Already present: {existing[0]}")
    for dest, data in destinations.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as output:
            output.write(data)
        print("Created", dest.relative_to(ROOT))


def from_archive(path, prepared):
    names = MEASURED + tuple("external/evidence/" + n for n in REFERENCES)
    if prepared:
        names += PREPARED
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the original R14 Additional_file_2.zip. Repacked copies differ.")
        stream.seek(0)
        with ZipFile(stream) as archive:
            emit({n: archive.read(n) for n in names})


def from_benchmark():
    """Package selected locally regenerated files. Digests describe this run only."""
    source = ROOT / "benchmark"
    members = {name: (source / name).read_bytes() for name in BENCHMARK}
    matrices = {}
    for scheme in ("ecfp4", "ecfp6", "atompair", "maccs", "torsion", "rdkit"):
        name = f"data/fp/{scheme}.npz"
        with (source / name).open("rb") as handle:
            matrices[name] = {"sha256": file_digest(handle, "sha256").hexdigest()}
    members["MATRIX_MANIFEST.json"] = json.dumps(matrices, indent=2).encode()
    members["SHA256SUMS.txt"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in members.items()
    ).encode()
    path = ROOT / "inputs" / "benchmark.zip"
    path.parent.mkdir(exist_ok=True)
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    print("Created local analysis input", path.relative_to(ROOT))


def main():
    cli = ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Original R14 Additional_file_2.zip")
    source.add_argument("--from-benchmark", action="store_true", help="Build a local inputs/benchmark.zip")
    source.add_argument("--references", action="store_true", help="Copy rebuilt patent reference files")
    cli.add_argument("--prepared", action="store_true", help="Also read existing ChEMBL structures")
    args = cli.parse_args()
    if args.prepared and not args.archive:
        cli.error("--prepared requires --archive")
    if args.archive:
        from_archive(args.archive, args.prepared)
    elif args.from_benchmark:
        from_benchmark()
    else:
        emit({"external/evidence/" + name: (ROOT / "external/intermediate" / name).read_bytes()
              for name in REFERENCES})


if __name__ == "__main__":
    main()
