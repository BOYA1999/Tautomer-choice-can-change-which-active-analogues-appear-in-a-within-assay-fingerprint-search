# Environment, external software and data

## Python environment

The reference machine ran 64-bit CPython 3.12.0 on Windows. The three requirements files pin the principal packages for each workflow. They are not a complete transitive environment lock or a guarantee of future wheel availability. The installed environment was used for checks. Installation in a new environment and other operating systems were not tested. Use [Python](https://www.python.org/downloads/) and an isolated environment. The following are installation instructions for a separate machine, not prerequisites to reading the source.

```sh
python -m venv env
```

Activate the environment with `env\Scripts\Activate.ps1` in PowerShell or `. env/bin/activate` on POSIX. Keep it outside your publication checkout. Run only the commands relevant to your workflow, from the repository root.

```sh
python -m pip install rdkit==2026.3.3
python -m pip install -r requirements.txt
python -m pip install -r requirements-plots.txt
```

The first command alone supports Tautomer Review from source. The numerical environment includes RDKit and additional dependencies for analysis and protein comparisons. Only install the plot group when needed. If building the software, the setuptools backend requires version 77 or later. Setuptools 81.0.0 was used for the local wheel build check. The product metadata specifies Python 3.10+ and RDKit 2026.3.3+. Stay with the reference versions for the study.

The recorded GPU build is torch 2.11.0+cu128. Choose a compatible build from the [official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/). For a compatible Windows or Linux CUDA 12.8 environment the study build can be requested as follows.

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-models.txt
```

An appropriate CPU build and R5_DEVICE=cpu can be used for AF4 where CUDA is unavailable. CPU equivalence and near-tie ordering were not established. AF6 optional inference uses the same model resources. The study scripts rely on Python assertions, multiprocessing and local file access. The optional raw benchmark uses substantial memory and platform-specific CPU affinity calls.

## Providers and package terms

The links point to the providers and package metadata. Use the pinned versions above and their accompanying notices. No package distributions, model weights, model Python files, GPU runtimes, fonts or commercial executables are included. The licence labels below summarize the inspected metadata. Consult the exact distribution and its bundled component notices before redistribution.

| External package or group | Source and licence information |
| --- | --- |
| RDKit | [Installation](https://www.rdkit.org/docs/Install.html) and [package](https://pypi.org/project/rdkit/). BSD-3-Clause |
| NumPy, pandas, SciPy, scikit-learn | [NumPy](https://pypi.org/project/numpy/), [pandas](https://pypi.org/project/pandas/), [SciPy](https://pypi.org/project/scipy/), [scikit-learn](https://pypi.org/project/scikit-learn/). BSD family with separate bundled-component notices |
| Numba, llvmlite, psutil, threadpoolctl | [Numba](https://pypi.org/project/numba/), [llvmlite](https://pypi.org/project/llvmlite/), [psutil](https://pypi.org/project/psutil/), [threadpoolctl](https://pypi.org/project/threadpoolctl/). BSD family. llvmlite also lists Apache-2.0 with LLVM exception |
| Biopython, Biotite, Gemmi | [Biopython](https://pypi.org/project/biopython/) licence agreement, [Biotite](https://pypi.org/project/biotite/) BSD-3-Clause, [Gemmi](https://pypi.org/project/gemmi/) MPL-2.0 |
| PyTorch and model libraries | [PyTorch](https://pytorch.org/) BSD-3-Clause, [Transformers](https://github.com/huggingface/transformers) Apache-2.0. Verify the pinned [tokenizers](https://github.com/huggingface/tokenizers) and [safetensors](https://github.com/huggingface/safetensors) distribution notices separately |
| Plotting | [Matplotlib](https://matplotlib.org/stable/project/license.html) licence, [Pillow](https://pypi.org/project/pillow/) MIT-CMU, [PyMuPDF](https://pymupdf.readthedocs.io/en/latest/about.html) AGPL or commercial terms. Review the applicable terms for any combined distribution. The AF4 plot helper imports fitz from PyMuPDF |
| Build and fonts | [setuptools](https://pypi.org/project/setuptools/) MIT. Use locally licensed Arial and Consolas or available fallbacks. Different font metrics can affect layout |

## External checkpoints

Use the provider's Files tab and download only the named files to an external directory. Preserve filenames and subdirectories. The R14 archive pins files by SHA-256. A repository's current main branch can change. Check the files against [model_files.json](af4/model_files.json) before use.

| Directory | Provider and local files | Verification boundary |
| --- | --- | --- |
| MODELS/chem | [DeepChem ChemBERTa-77M-MLM](https://huggingface.co/DeepChem/ChemBERTa-77M-MLM/tree/main) — config.json, pytorch_model.bin, tokenizer.json | No original commit was specified. File hashes identify the study inputs. A redistribution licence for this exact checkpoint could not be confirmed |
| MODELS/mol | [IBM Research MoLFormer-XL-both-10pct](https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/tree/361063d0ad524ef77cf39b08469f6be770dc550f) — config.json, configuration_molformer.py, model.safetensors, modeling_molformer.py, tokenizer.json, tokenizer_config.json | Provider lists Apache-2.0 at the linked revision. The two Python modules also carry Apache notices. They execute during inference. Inspect them independently |

Use the provider versions only when permitted. The AF4 full runner requires explicit opt-in for reviewed model code. The AF6 optional wrapper also imports the separately supplied model modules and verified original AF4 study source. It does not use that flag. These input trees must be trusted.

The original molecular depictions were prepared with Canvas 2D and Maestro Sketcher from Schrödinger Suite 2025-3 build 131. The analytical code and the AF4 renderer use no proprietary executable. To recreate original drawing assets separately, obtain the licensed installer for that release from [Schrödinger](https://www.schrodinger.com/) or the [customer portal](https://my.schrodinger.com/support), run the platform installer and configure the permitted licence with the vendor's licence manager. Access to that historical build was not verified. Original drawing workflows and assets are outside this distribution.

## Data and ownership

The code licence covers the authors' software. Original AF2, AF4, AF8, AF9 and AF10 notices and the nested benchmark carry the same MIT notice. The study declares the authors' analysis code under MIT, including the AF6 analysis stages. AF6 itself contains inherited notices only under its reference subdirectories. The declaration is not a per-file authorship audit or independent proof of rights.

ChEMBL 37 records and derivatives are identified in the archive notices under CC BY-SA 3.0. The selected BindingDB-curated patent records are identified under CC BY 4.0. See [ChEMBL](https://www.ebi.ac.uk/chembl/), [BindingDB](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp), [MOSES](https://github.com/molecularsets/moses), [ZINC](https://zinc15.docking.org/) and [wwPDB](https://www.wwpdb.org/) for source-specific conditions. Exact public access to monthly snapshots, project supplements and annotated inputs has not been established. Detailed source filenames and private working layouts are in [AF2](af2/README.md) and [AF6](af6/README.md). No study data or generated reports are part of this code distribution.
