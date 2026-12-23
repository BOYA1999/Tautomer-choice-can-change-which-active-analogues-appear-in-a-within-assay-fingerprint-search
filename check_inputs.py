"""Check private study archives and optional local checkpoints without executing them."""
import argparse
import hashlib
import json
from pathlib import Path

ARCHIVES = {2: 'f30d2938a200f226881219c3220da6bb96b3d2f70b1df03341eb6605d9ade568',
            4: '03a3defe54281a3337e6feaef8f758bac93fd8293b4e73d802267b4b4c18682b',
            6: '94bb3edfd8cab772db5ce683dd0b48bbc85ff645910fbc124b5755cb8ae0a3ac',
            8: 'ea6d44aafb0c011996fae8e796a3df4e3609f8f0c9f5d9f46ceffb5f6362ddb8'}


def verify(path, expected, label):
    if not path.is_file():
        raise SystemExit("Missing file: " + label)
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise SystemExit("Different bytes: " + label)
    print("Matched", label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("numbers", type=int, choices=tuple(ARCHIVES), nargs="+")
    parser.add_argument("--models", type=Path, help="external directory containing chem/ and mol/")
    args = parser.parse_args()
    for number in args.numbers:
        name = f"Additional_file_{number}.zip"
        verify(args.data / name, ARCHIVES[number], name)
    if args.models:
        manifest = Path(__file__).resolve().parent / "af4" / "model_files.json"
        files = json.loads(manifest.read_text(encoding="utf-8"))["model_files"]
        for name, digest in files.items():
            verify(args.models / name, digest, name)


if __name__ == "__main__":
    main()
