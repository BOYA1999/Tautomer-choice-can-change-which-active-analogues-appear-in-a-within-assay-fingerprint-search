# Frozen encoders and shortlist decisions

Run commands from this directory. Use absolute paths for DATA, MODELS and each NEW_* argument. Keep inputs and work directories outside the source tree. Outputs are private and work directories must be new. The runner checks SHA-256 identities and reads only selected archive members. Leave Python assertions enabled.

| Mode | Required external files | What is calculated |
| --- | --- | --- |
| check | R14 archives 2 and 4 | Test archived lists against measurements, ECFP4 order, atom mappings, eligibility, replacement and matching rules. No new embeddings. |
| stats | R14 archive 4 | Refit panel summaries and bootstrap contrasts from archived query and decision rows. Compare the regenerated files to external references. |
| full | R14 archives 2 and 4 plus the nine matching checkpoint files | Encode the prepared structures again, regenerate fingerprints, rankings, outcomes and decision analyses, compare with archived tables and arrays. |
| render | R14 archives 2 and 4 and the original ChemBERTa tokenizer | Draw figures 1–9 and S8 from externally supplied tables and vector depictions. No weight files or proprietary application needed. |

```sh
python -B replay.py check DATA --work NEW_CHECK
python -B replay.py stats DATA --work NEW_STATS
python -B render.py DATA --work NEW_PLOTS --tokenizer MODELS/chem/tokenizer.json
```

The figure renderer selects the supplied PDF depictions and reads the numerical tables in the archives. It uses Matplotlib, Pillow, PyMuPDF and tokenizers. The original layout used Arial and Consolas. Font substitution can change rendering. The structure drawing program, artwork, graphical abstract, document layout and table assembly are excluded. Programs in publication/code are internal to render.py.

## Full inference

Review [the dependency and model notes](../DEPENDENCIES.md) first. Use the two provider directories `MODELS/chem` and `MODELS/mol`. The complete file list and required SHA-256 values are in `model_files.json`. Model files are never fetched automatically. The full mode copies only the verified files to private work storage, then imports the local MoLFormer model definitions. A matching hash identifies bytes and cannot establish safety or permission. Review the code and model terms before enabling it.

```sh
python -B replay.py full DATA --models MODELS --allow-reviewed-model-code --work NEW_FULL
```

The script sets R5_ROOT in its child processes. R5_DEVICE can be cpu or cuda. The recorded CUDA run used float32, PyTorch 2.11.0+cu128 and a GeForce RTX 5070. A different backend can change near ties and output bytes. The script keeps the rebuild on mismatch. Use `NEW_FULL/cache` as the prior-series embedding cache when checking AF6. The private `models` and `cache` folders include third-party files or derived arrays and must stay outside a public checkout.

AF2 provides curated structures and original ECFP4 comparisons. AF4 supplies external reference tables, eligible top-20 arrays and tie checks. Full mode recomputes model rankings and checks the eligible slices before the decision code uses the reference arrays. It does not select panels from raw databases. The study's public assay identifiers remain as example selectors. Embedded outcome assertions have been replaced by input-derived checks or comparisons with the external archive. The digest-only configuration omits machine metadata and measured model statistics. The AF6 optional encoder wrapper checks the unmodified upstream AF4 source separately.
