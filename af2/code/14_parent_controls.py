"""Table S9. Compare parent preparation alone on the common MOSES controls."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import gzip
import hashlib
import lzma

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

import lib_core as chem

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'inputs'
OUT = ROOT / 'sensitivity'
EDITS = ('tautomer', 'charge', 'salt', 'shuffle')
PAIRS = OUT / 'parent_prep_pairs.csv.gz'
SUMMARY = OUT / 'parent_prep_summary.csv'


def packed(smiles):
    """Match the 2,048-bit binary ECFP4 packing used by code/13_fp.py."""
    bits = chem.fp_bits(Chem.MolFromSmiles(smiles), 'ecfp4')
    assert bits is not None and bits.size == 2048
    return np.packbits(bits)


def parent(smiles):
    """Run the original preparation up to and including uncharging."""
    result = chem.standardize_smiles(smiles, tautomer=False)
    if not result:
        raise ValueError('Parent preparation failed: ' + smiles)
    return result


def digest(bits):
    return hashlib.sha256(bits.tobytes()).hexdigest()


def rebuild():
    with ZipFile(INPUT / 'benchmark.zip') as bench:
        assert bench.read('code/lib_core.py').replace(b'\r\n', b'\n') == Path(chem.__file__).read_bytes().replace(b'\r\n', b'\n')
        source = pd.read_csv(bench.open('data/subset_membership.csv'))
    source = source[source.is_query.eq(1)].sort_values('lib_pos')
    assert len(source) == source.lib_pos.nunique() == 2000
    library = np.frombuffer(lzma.decompress((INPUT / 'index.xz').read_bytes()),
                            dtype=np.uint8).reshape((100000, 256))
    with np.load(INPUT / 'variants.npz', allow_pickle=False) as variants:
        ids = variants['ids'].tolist()
        raw = {name: variants[name] for name in EDITS}
    lookup = {pos: j for j, pos in enumerate(ids)}
    assert len(lookup) == len(ids) > 0
    te = chem.new_tautomer_enumerator()
    seen = []
    counts = {name: 0 for name in EDITS}
    rows = []
    for query in source.itertuples(index=False):
        pos = query.lib_pos
        # Reconstruct the original indexed member, including canonicalization.
        ref = chem.standardize_smiles(query.raw_smiles, tautomer=True)
        assert ref and np.array_equal(packed(ref), library[pos]), pos
        alternatives = chem.make_variants(Chem.MolFromSmiles(ref), te, seed_key=ref)
        for name in EDITS:
            counts[name] += int(alternatives[name] is not None)
        if any(alternatives[name] is None for name in EDITS):
            continue
        seen.append(pos)
        j = lookup[pos]
        # Now apply the same preparation to both sides, stopping before
        # canonical tautomer selection. Compare canonical SMILES separately.
        base = parent(ref)
        base_fp = packed(base)
        for name in EDITS:
            alt = alternatives[name]
            alt_fp = packed(alt)
            assert np.array_equal(alt_fp, raw[name][j]), (pos, name)
            after = parent(alt)
            after_fp = packed(after)
            rows.append(dict(
                lib_pos=pos, moses_row_0based=query.moses_row_0based, edit=name,
                reference=ref, variant=alt, prepared_reference=base, prepared_variant=after,
                index_sha256=digest(library[pos]), raw_variant_sha256=digest(alt_fp),
                prepared_reference_sha256=digest(base_fp), prepared_variant_sha256=digest(after_fp),
                raw_fp_equal=int(np.array_equal(library[pos], alt_fp)),
                prepared_reference_matches_index=int(np.array_equal(library[pos], base_fp)),
                prepared_fp_equal=int(np.array_equal(base_fp, after_fp)),
                prepared_smiles_equal=int(base == after)))
    assert seen == ids
    assert all(len(ids) <= v <= len(source) for v in counts.values()), counts
    print('Eligible edits among 2,000 source queries:', counts)
    print('Verified 2,000 index vectors and', len(rows), 'raw variant vectors.')
    return pd.DataFrame(rows)


def summarize(pairs):
    common = pd.read_csv(OUT / 'common_inputs.csv')
    assert common.lib_pos.nunique() == len(common) > 0
    assert len(pairs) == 4 * len(common)
    assert set(pairs.edit) == set(EDITS)
    assert not pairs.duplicated(['lib_pos', 'edit']).any()
    assert pairs.prepared_smiles_equal.eq(
        pairs.prepared_reference.eq(pairs.prepared_variant).astype(int)).all()
    for col, left, right in [
        ('raw_fp_equal', 'index', 'raw_variant'),
        ('prepared_reference_matches_index', 'index', 'prepared_reference'),
        ('prepared_fp_equal', 'prepared_reference', 'prepared_variant')]:
        match = pairs[left + '_sha256'].eq(pairs[right + '_sha256'])
        assert pairs[col].eq(match.astype(int)).all()
    results = []
    for name in EDITS:
        part = pairs[pairs.edit.eq(name)]
        assert part.lib_pos.tolist() == common.lib_pos.tolist()
        results.append(dict(edit=name, n=len(part),
                            raw_replacements=common[name].sum(),
                            raw_fp_equal=part.raw_fp_equal.sum(),
                            prepared_reference_matches_index=part.prepared_reference_matches_index.sum(),
                            prepared_fp_equal=part.prepared_fp_equal.sum(),
                            prepared_smiles_equal=part.prepared_smiles_equal.sum()))
    out = pd.DataFrame(results)
    return out


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator='\n').encode('utf-8')


def main():
    if not __debug__:
        raise RuntimeError('Run Python with assertions enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check', action='store_true', help='Check tables without rebuilding structures')
    group.add_argument('--write', action='store_true', help='Rebuild and replace the two output tables')
    args = parser.parse_args()
    print('RDKit', rdBase.rdkitVersion, flush=True)
    pairs = pd.read_csv(PAIRS) if args.check else rebuild()
    summary = summarize(pairs)
    if args.write:
        with PAIRS.open('wb') as f:
            with gzip.GzipFile(fileobj=f, mode='wb', filename='', mtime=0) as gz:
                gz.write(csv_bytes(pairs))
        SUMMARY.write_bytes(csv_bytes(summary))
    else:
        if not args.check:
            assert csv_bytes(pairs) == gzip.decompress(PAIRS.read_bytes())
        assert csv_bytes(summary) == SUMMARY.read_bytes()
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
