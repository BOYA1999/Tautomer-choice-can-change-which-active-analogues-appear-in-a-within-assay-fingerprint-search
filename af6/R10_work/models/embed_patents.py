"""Embed one-column SMILES inputs using the frozen encoders in Additional file 4.

Run under Python 3.12 with the dependencies from that archive. Each row in the
output arrays corresponds to the same row of strings.csv. Only SMILES strings
are passed to the encoders. The ranking step must exclude each assay containing
any unsupported input. It must never rank the zero-filled placeholder rows.
"""
import argparse
import gc
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

sys.dont_write_bytecode = True
os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HUB_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
# On Windows the PyTorch DLLs must initialize before loading pandas.
import torch
import numpy as np
import pandas as pd

SOURCES = {
    "study/embed.py": "981210a6f6ac9cd0606c3841feaa597102c8acd8ea8f002ca11ec4303fc0e6dc",
    "study/prepare.py": "3368113bc23362afbe33605bb8375b377017a95f30bcb2f01018cae4ee41b34d",
    "run/model_manifest.json": "82ddb426a8892038019880a5898e0a07c31666126b85da61f2b751da001ff385",
}
NAMES = {"chem": ["ChemBERTa", "ChemMean"], "mol": ["MolCore", "MoLFormer"], "atom": ["ChemAtom"]}
TOKENS = re.compile(r"\[[^\]]+\]|Br|Cl|%\d\d|.")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(directory, expected):
    for name, sha in expected.items():
        if digest(directory / name) != sha:
            raise ValueError(f"Unexpected SHA-256 for {name}")


def prepare_models(archive, model_dir, out):
    verify(archive, SOURCES)
    prior = json.loads((archive / "run/model_manifest.json").read_text(encoding="utf8"))
    verify(model_dir, prior["model_files"])
    if model_dir.name != "models":
        raise ValueError("The directory containing chem/ and mol/ must be called models.")
    os.environ.update(R5_ROOT=str(out), HF_HOME=str(out / "hf"))
    sys.path.insert(0, str(archive / "study"))
    import embed
    embed.work, embed.models, embed.cache = model_dir.parent, model_dir, out
    if Path(embed.__file__).resolve() != archive / "study/embed.py":
        raise ImportError("Unexpected embedding module")
    # Neither tokenizer may truncate input before eligibility is checked.
    for kind in ["chem", "mol"]:
        tokenizer = embed.Tokenizer.from_file(str(model_dir / kind / "tokenizer.json"))
        if tokenizer.truncation is not None or tokenizer.padding is not None:
            raise ValueError(f"Unexpected tokenizer configuration: {kind}")
    versions = {k: md.version(k) for k in prior["packages"]}
    device = embed.torch.cuda.get_device_name(0) if embed.device == "cuda" else embed.device
    return embed, {
        "source_sha256": SOURCES, "model_files": prior["model_files"], "packages": versions,
        "same_packages_as_reference": versions == prior["packages"], "python": sys.version,
        "device": device, "seed": 20261214, "batch_size": 128, "dtype": "float32",
        "limits_including_special_tokens": {"chem": 514, "mol": 202, "atom": 514},
        "truncation": False, "inference": [], "reference_input_sha256": prior["inputs"],
    }


def encode(api, name, seq, ok, out):
    # Match the published token ordering, batch sizes, pooling and model calls.
    # A temporary memory map bounds RAM use when expanding repeated sequences.
    model = api.load("mol" if name == "mol" else "chem")
    unique = sorted({x for x, valid in zip(seq, ok) if valid}, key=lambda x: (len(x), x))
    if not unique or len(unique[0]) <= 2:
        raise ValueError(f"No usable interior tokens in {name}")
    dim = model.config.hidden_size
    if name != "mol" and len(unique[-1]) + model.config.pad_token_id >= model.config.max_position_embeddings:
        raise ValueError("Insufficient position embeddings for a ChemBERTa input")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        vec = np.memmap(Path(tmp) / "pooled.f32", mode="w+", shape=(len(unique), 2, dim), dtype="float32")
        for i in range(0, len(unique), 128):
            part = unique[i:i + 128]
            a = api.batch(model, part)
            if not np.isfinite(a).all() or np.any(np.linalg.norm(a, axis=-1) == 0):
                raise ValueError(f"Invalid representation, {name} at batch start {i}")
            vec[i:i + len(part)] = a
            if i % 10240 == 0:
                print(name, i, len(unique), flush=True)
        check = np.linspace(0, len(unique) - 1, 52, dtype=int)
        alt = api.batch(model, [unique[i] for i in check]).astype("float64")
        orig = vec[check].astype("float64")
        agree = (alt * orig).sum(-1) / np.linalg.norm(alt, axis=2) / np.linalg.norm(orig, axis=2)
        if not np.min(agree) > 0.99999:
            raise ValueError(f"Rebatching check failed for {name}")
        index = {seq_i: j for j, seq_i in enumerate(unique)}
        ids = np.fromiter((index.get(s, 0) for s in seq), dtype=np.int64, count=len(seq))
        for col, output_name in enumerate(NAMES[name]):
            dest = out / (output_name + ".npy")
            target = np.lib.format.open_memmap(dest, mode="w+", dtype="float32", shape=(len(seq), dim))
            for start in range(0, len(ids), 4096):
                sel = slice(start, start + 4096)
                data = vec[ids[sel], col]
                data[~ok[sel]] = 0
                target[sel] = data
            target.flush()
            del target
        del vec
    return dict(mode=name, unique_sequences=len(unique), dims=dim, rebatched_min_cosine=float(agree.min()))


def counts(smiles, out):
    vocab = sorted({s for row in smiles for s in TOKENS.findall(row)})
    lookup = {token: i for i, token in enumerate(vocab)}
    c = np.lib.format.open_memmap(out / "TokenCount.npy", mode="w+", dtype="uint16",
                                  shape=(len(smiles), len(vocab)))
    for i, row in enumerate(smiles):
        c[i] = np.bincount([lookup[s] for s in TOKENS.findall(row)], minlength=len(vocab))
    c.flush()
    (out / "token_vocabulary.json").write_text(json.dumps(vocab, indent=2), encoding="utf8")


def run():
    if not __debug__:
        raise RuntimeError("Run without -O to retain the reference checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strings", type=Path, required=True, help="One-column CSV, header smiles")
    parser.add_argument("--af4", type=Path, required=True, help="Directory containing study/embed.py")
    parser.add_argument("--models", type=Path, required=True, help="Verified models/ from get_models.py")
    parser.add_argument("--out", type=Path, required=True, help="Fresh directory for output arrays and checks")
    parser.add_argument("--compare", type=Path, help="Optional directory of reference arrays for identical inputs")
    a = parser.parse_args()
    start = time.monotonic()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "model_manifest.json").exists():
        raise FileExistsError("Choose a fresh output directory")
    source = pd.read_csv(a.strings, keep_default_na=False, dtype=str)
    if list(source) != ["smiles"] or source.empty or source.smiles.duplicated().any() or source.smiles.str.strip().eq("").any():
        raise ValueError("Expected a single smiles column of distinct nonempty strings")
    smiles = source.smiles.tolist()
    strings = out / "strings.csv"
    if a.strings.resolve() != strings:
        shutil.copyfile(a.strings, strings)
    api, info = prepare_models(a.af4.resolve(), a.models.resolve(), out)
    info["inputs"] = digest(strings)
    info["script_sha256"] = digest(Path(__file__))
    codes, ok = api.tokens(smiles)
    qc = pd.read_csv(out / "token_quality.csv")
    info["counts"] = {
        "distinct_strings": len(smiles), "supported": int(ok.sum()),
        "unsupported": int((~ok).sum()),
        "supported_max_lengths": {k: int(qc.loc[ok, k + "_length"].max()) for k in NAMES},
        "supported_loss": {k: int(qc.loc[ok, k].sum()) for k in ("chem_loss", "mol_loss", "atom_unknown")},
    }
    print("Tokenization", info["counts"], info["device"], flush=True)
    for method in NAMES:
        stat = encode(api, method, codes.pop(method), ok, out)
        info["inference"].append(stat)
        gc.collect()
        api.torch.cuda.empty_cache()
        print(stat, round(time.monotonic() - start, 1), "seconds elapsed", flush=True)
    counts(smiles, out)
    files = ["strings.csv", "token_quality.csv", "TokenCount.npy"]
    files.extend(s + ".npy" for values in NAMES.values() for s in values)
    info["outputs_sha256"] = {s: digest(out / s) for s in files}
    if a.compare:
        verify(a.compare, info["outputs_sha256"])
        info["identical_to_reference_arrays"] = True
        print("Identical source, token quality and all six matrices", flush=True)
    (out / "model_manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    print("Finished", round(time.monotonic() - start, 1), "seconds", flush=True)


if __name__ == "__main__":
    run()
