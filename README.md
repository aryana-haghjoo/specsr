<div align="center">

# specsr

**Physics-informed deep learning for super-resolving galaxy spectra**

[![arXiv](https://img.shields.io/badge/arXiv-2603.18357-b31b1b.svg?logo=arxiv)](https://arxiv.org/abs/2603.18357)
[![ADS](https://img.shields.io/badge/NASA%20ADS-2603.18357-0b3d91?logo=nasa&logoColor=white)](https://ui.adsabs.harvard.edu/abs/arXiv:2603.18357)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21943196.svg)](https://doi.org/10.5281/zenodo.21943196)
[![Zenodo downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fzenodo.org%2Fapi%2Frecords%2F21943196&query=%24.stats.downloads&label=Zenodo%20downloads&color=1682d4)](https://doi.org/10.5281/zenodo.21943196)
[![Zenodo views](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fzenodo.org%2Fapi%2Frecords%2F21943196&query=%24.stats.views&label=Zenodo%20views&color=1682d4)](https://doi.org/10.5281/zenodo.21943196)
[![Software Heritage](https://archive.softwareheritage.org/badge/origin/https://github.com/aryana-haghjoo/specsr/)](https://archive.softwareheritage.org/browse/origin/?origin_url=https://github.com/aryana-haghjoo/specsr)
[![Cite this](https://img.shields.io/badge/cite-CITATION.cff-blueviolet)](https://github.com/aryana-haghjoo/specsr/blob/main/CITATION.cff)

[![PyPI](https://img.shields.io/pypi/v/specsr?logo=pypi&logoColor=white)](https://pypi.org/project/specsr/)
[![Python versions](https://img.shields.io/pypi/pyversions/specsr?logo=python&logoColor=white)](https://pypi.org/project/specsr/)
[![Status](https://img.shields.io/pypi/status/specsr)](https://pypi.org/project/specsr/)
[![Wheel](https://img.shields.io/pypi/wheel/specsr)](https://pypi.org/project/specsr/)
[![Format](https://img.shields.io/pypi/format/specsr)](https://pypi.org/project/specsr/)
[![Implementation](https://img.shields.io/pypi/implementation/specsr)](https://pypi.org/project/specsr/)
[![Downloads per month](https://img.shields.io/pypi/dm/specsr?label=downloads)](https://pypistats.org/packages/specsr)
[![Total downloads](https://static.pepy.tech/badge/specsr)](https://pepy.tech/projects/specsr)
[![License: MIT](https://img.shields.io/github/license/aryana-haghjoo/specsr)](https://github.com/aryana-haghjoo/specsr/blob/main/LICENSE)

[![CI](https://github.com/aryana-haghjoo/specsr/actions/workflows/ci.yml/badge.svg)](https://github.com/aryana-haghjoo/specsr/actions/workflows/ci.yml)
[![Deploy docs](https://github.com/aryana-haghjoo/specsr/actions/workflows/docs.yml/badge.svg)](https://github.com/aryana-haghjoo/specsr/actions/workflows/docs.yml)
[![Publish to PyPI](https://github.com/aryana-haghjoo/specsr/actions/workflows/publish.yml/badge.svg)](https://github.com/aryana-haghjoo/specsr/actions/workflows/publish.yml)
[![Documentation](https://img.shields.io/badge/docs-github.io-brightgreen?logo=readthedocs&logoColor=white)](https://aryana-haghjoo.github.io/specsr/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Tested with pytest](https://img.shields.io/badge/tested%20with-pytest-0a9edc?logo=pytest&logoColor=white)](https://pytest.org)
[![Docs by Sphinx](https://img.shields.io/badge/made%20with-Sphinx-000000?logo=sphinx&logoColor=white)](https://www.sphinx-doc.org)

[![Tutorial: quickstart](https://img.shields.io/badge/tutorial-quickstart-f37626?logo=jupyter&logoColor=white)](https://github.com/aryana-haghjoo/specsr/blob/main/tutorials_for_user/01_quickstart.ipynb)
[![Tutorial: your own spectrum](https://img.shields.io/badge/tutorial-your%20own%20spectrum-f37626?logo=jupyter&logoColor=white)](https://github.com/aryana-haghjoo/specsr/blob/main/tutorials_for_user/02_your_own_spectrum.ipynb)
[![Tutorial: batches and trust](https://img.shields.io/badge/tutorial-batches%20and%20trust-f37626?logo=jupyter&logoColor=white)](https://github.com/aryana-haghjoo/specsr/blob/main/tutorials_for_user/03_batches_and_trust.ipynb)
[![Model weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-model%20weights-yellow)](https://huggingface.co/aryana-haghjoo/specsr)

[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org)
[![SciPy](https://img.shields.io/badge/SciPy-8caae6?logo=scipy&logoColor=white)](https://scipy.org)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c)](https://matplotlib.org)
[![Powered by Astropy](https://img.shields.io/badge/powered%20by-Astropy-orange?logo=astropy&logoColor=white)](https://www.astropy.org)
[![JWST](https://img.shields.io/badge/telescope-JWST-1a1a4b?logo=nasa&logoColor=white)](https://webbtelescope.org)

[![Release](https://img.shields.io/github/v/release/aryana-haghjoo/specsr?logo=github)](https://github.com/aryana-haghjoo/specsr/releases)
[![Release date](https://img.shields.io/github/release-date/aryana-haghjoo/specsr)](https://github.com/aryana-haghjoo/specsr/releases)
[![Commits since release](https://img.shields.io/github/commits-since/aryana-haghjoo/specsr/latest)](https://github.com/aryana-haghjoo/specsr/commits/main)
[![Last commit](https://img.shields.io/github/last-commit/aryana-haghjoo/specsr)](https://github.com/aryana-haghjoo/specsr/commits/main)
[![Commit activity](https://img.shields.io/github/commit-activity/y/aryana-haghjoo/specsr)](https://github.com/aryana-haghjoo/specsr/pulse)
[![Contributors](https://img.shields.io/github/contributors/aryana-haghjoo/specsr)](https://github.com/aryana-haghjoo/specsr/graphs/contributors)
[![Top language](https://img.shields.io/github/languages/top/aryana-haghjoo/specsr)](https://github.com/aryana-haghjoo/specsr/search?l=python)
[![Languages](https://img.shields.io/github/languages/count/aryana-haghjoo/specsr)](https://github.com/aryana-haghjoo/specsr)
[![Code size](https://img.shields.io/github/languages/code-size/aryana-haghjoo/specsr)](https://github.com/aryana-haghjoo/specsr)
[![Repository size](https://img.shields.io/github/repo-size/aryana-haghjoo/specsr)](https://github.com/aryana-haghjoo/specsr)

[![Stars](https://img.shields.io/github/stars/aryana-haghjoo/specsr?style=social)](https://github.com/aryana-haghjoo/specsr)
[![Forks](https://img.shields.io/github/forks/aryana-haghjoo/specsr?style=social)](https://github.com/aryana-haghjoo/specsr/forks)
[![Watchers](https://img.shields.io/github/watchers/aryana-haghjoo/specsr?style=social)](https://github.com/aryana-haghjoo/specsr)
[![Open issues](https://img.shields.io/github/issues/aryana-haghjoo/specsr)](https://github.com/aryana-haghjoo/specsr/issues)
[![Closed issues](https://img.shields.io/github/issues-closed/aryana-haghjoo/specsr)](https://github.com/aryana-haghjoo/specsr/issues?q=is%3Aissue+is%3Aclosed)
[![Open pull requests](https://img.shields.io/github/issues-pr/aryana-haghjoo/specsr)](https://github.com/aryana-haghjoo/specsr/pulls)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)](https://github.com/aryana-haghjoo/specsr/pulls)

</div>

---

`specsr` sharpens low-resolution galaxy spectra by roughly a factor of ten in
resolving power (R ~ 100 → R ~ 1000), recovering narrow emission-line structure —
including blended doublets such as [O III] λλ4959,5007 and Hβ — that is
unresolvable at prism resolution. It is trained on paired JWST/NIRSpec
observations from JADES, where each galaxy contributes a prism spectrum and a
stitched medium-resolution grating reference.

```python
from specsr.inference import SpecSRPipeline

pipeline = SpecSRPipeline.from_pretrained()      # weights fetched from the Hub
result = pipeline(flux_low, wavelength_low)      # your own wavelength grid

result.sr1           # super-resolved spectrum
result.sr2           # after physics-informed line refinement
result.sr2_sigma     # wavelength-dependent predictive uncertainty
result.z             # inferred redshift, with result.z_sigma
result.wavelength    # the model's grid, in microns
```

Pass `wavelength_low` unless your spectrum is already on `pipeline.wavelength`:
the input is then resampled onto the model's grid by **integration** rather than
interpolation, so line flux is preserved. `SpecSRPipeline.from_checkpoints(dir)`
loads a local set of weights instead of the Hub.

> [!IMPORTANT]
> **The model does not predict absolute flux scale.** Each spectrum is
> standardised independently during training, so what is learned is a mapping
> from shape to shape, and output is returned on the *input's* scale. Compare in
> normalised units.

## Installation

```bash
pip install "specsr[hub]"
```

PyTorch is required. On a GPU machine, install the build matching your driver
from the [official index](https://pytorch.org/get-started/locally/) *before*
installing `specsr`, so pip does not resolve a mismatched CUDA stack. Extras:
`[hub]` for automatic weight download, `[train]` for the training stack,
`[all]` for everything. To track `main` instead of a release:
`pip install "git+https://github.com/aryana-haghjoo/specsr.git#egg=specsr[hub]"`.

## Tutorials

Three executable notebooks in [`tutorials_for_user/`](https://github.com/aryana-haghjoo/specsr/blob/main/tutorials_for_user/), with
real held-out JADES spectra bundled so they run with no survey data and no
configuration:

| notebook | covers |
|---|---|
| [`01_quickstart.ipynb`](https://github.com/aryana-haghjoo/specsr/blob/main/tutorials_for_user/01_quickstart.ipynb) | run the chain on one spectrum, read the output, plot it fairly |
| [`02_your_own_spectrum.ipynb`](https://github.com/aryana-haghjoo/specsr/blob/main/tutorials_for_user/02_your_own_spectrum.ipynb) | arbitrary wavelength grids, resampling, and what grid coarseness does to lines |
| [`03_batches_and_trust.ipynb`](https://github.com/aryana-haghjoo/specsr/blob/main/tutorials_for_user/03_batches_and_trust.ipynb) | batches, uncertainty calibration, flux recovery vs line brightness, failure modes |

## How it works

![Three-stage spectral super-resolution pipeline](https://raw.githubusercontent.com/aryana-haghjoo/specsr/main/docs/_static/architecture.png)

Three stages, trained in sequence, each freezing the one before it:

| stage | role | parameters |
|---|---|---:|
| **SR1** | 1D residual CNN backbone: prism → grating-like reconstruction, with a per-pixel variance | 1,391,042 |
| **ZHead** | redshift inference from SR1's output; a softmax PDF over 1,024 bins spanning 0 ≤ z ≤ 15 | 710,145 |
| **SR2** | residual refiner: attention over 98 emission-line tokens, each a parametric Gaussian gated by a supervised presence probability, plus a CNN continuum branch | 1,000,518 |

Every number on the diagram is read off the released checkpoints at draw time by
[`scripts/make_architecture_figure.py`](https://github.com/aryana-haghjoo/specsr/blob/main/scripts/make_architecture_figure.py), and
its inset panels are real predictions for a held-out galaxy — a retrain that
changes a width or a depth changes the figure rather than silently invalidating
it. [`ARCHITECTURE.md`](https://github.com/aryana-haghjoo/specsr/blob/main/ARCHITECTURE.md) explains the design and the invariants
the code enforces.

## What it does and does not do

Deblends features unresolved at prism resolution, improves emission-line S/N for
[O II], Hβ, [O III] and Hα, reaches noise-limited residuals above ~2 µm, and
recovers redshift information approaching that of the high-resolution reference.
It applies a *learned prior* from the training distribution: it cannot
reconstruct features that have no statistical relationship with the prism data.

Limitations, all measured rather than suspected:

- **Absolute flux scale is not predicted** — only spectral shape.
- **Line-flux recovery is a strong function of line brightness.** Bright lines
  keep most of their flux; faint ones are systematically under-recovered. Any
  flux-accuracy figure quoted without a signal-to-noise cut attached is
  meaningless.
- **Super-resolution does not improve line fluxes over the input.** Measured
  with profile fits, the prism already recovers the total flux of strong lines
  (median ratio to the reference 0.91–1.09, 2–11% of lines off by more than a
  factor of two); the reconstruction is lower and more scattered (0.72–0.87,
  24–30%). Take total line fluxes from the input spectrum.
- **The redshift head is a conditioning stage, not a redshift pipeline.** Its
  catastrophic-outlier rate is high enough that a redshift should be checked
  against the line positions it implies.
- **Super-resolution does not beat direct fitting of the prism** on the [O III]
  doublet-ratio test.
- The paired training sample is small by machine-learning standards, and
  generalisation to populations underrepresented in JADES — very dusty systems,
  low-mass galaxies, the highest-redshift sources — is not established.
- Performance degrades below ~1.5 µm, where both the input and the reference
  have low S/N.

The [model card](https://huggingface.co/aryana-haghjoo/specsr) carries the full
performance tables, with scatter and sample sizes.

## Command line

```bash
specsr build-dataset --release DR4      # raw JADES x1d products -> paired dataset

specsr train sr1   --config configs/sr1.yaml --out-dir runs/sr1
specsr train zhead --config configs/zhead.yaml --source sr1 --out-dir runs/zhead \
    --sr1-ckpt runs/sr1/best_superres_model.pth --sr1-config configs/sr1.yaml
specsr train sr2   --config configs/sr2.yaml --out-dir runs/sr2 \
    --sr1-ckpt runs/sr1/best_superres_model.pth --sr1-config configs/sr1.yaml \
    --zhead-ckpt runs/zhead/best_zhead.pth

specsr infer --dataset data/paired_DR4_logR.npz --idx 0 10 42 --save predictions.npz
specsr evaluate line-flux
```

Upstream checkpoints are named explicitly rather than discovered, so every model
records what it was trained on top of. Everything the package writes — figures,
predictions, evaluation tables — goes under `SPECSR_OUTPUT_DIR` (default
`./outputs`). See the [training guide](https://github.com/aryana-haghjoo/specsr/blob/main/docs/guides/training.md).

## Data

Raw JWST/JADES data is not distributed with the package. You need it only to
rebuild the dataset or retrain — running the released models on your own spectra
requires nothing but the weights, which download on first use.

```bash
export SPECSR_JADES_ROOT=/path/to/JADES_data   # contains DR3/, DR4/, ...
export SPECSR_DATA_DIR=/path/to/derived        # where built products are written
specsr build-dataset --release DR4
```

The [data guide](https://github.com/aryana-haghjoo/specsr/blob/main/docs/guides/data.md) covers where to download each release and
the directory layout the builder expects.

**Splits are drawn over parent galaxies, never over rows.** Each galaxy
contributes 21 highly correlated rows — one real spectrum plus 20 augmented
realisations — and only training galaxies are augmented, so a held-out galaxy
contributes exactly its real spectrum and nothing synthetic derived from it. The
splitter refuses to return a split that leaks a galaxy across the boundary.

```python
from specsr.data.splits import get_training_split
train_idx, val_idx, path = get_training_split("data/paired_DR4_logR.npz")
```

## Repository layout

```
src/specsr/          all library code (see ARCHITECTURE.md)
configs/             stage configs and W&B sweep definitions
scripts/             thin entry points: argument parsing and file IO only
tests/               unit tests plus checkpoint-reproduction guards
tutorials_for_user/  executable notebooks with bundled sample spectra
docs/                Sphinx documentation
```

Documentation is at <https://aryana-haghjoo.github.io/specsr/>, or build it
locally with `pip install "specsr[docs]"` then
`sphinx-build -b html docs docs/_build/html`.

## Citation

Please cite the paper for the method, and the Zenodo record if you need to
reference a specific version of the code:

```bibtex
@software{haghjoo2026specsr_code,
  author    = {Haghjoo, Aryana},
  title     = {specsr: physics-informed super-resolution of JWST/NIRSpec prism spectra},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21943196},
  url       = {https://doi.org/10.5281/zenodo.21943196},
  note      = {Concept DOI; resolves to the latest version}
}
```

```bibtex
@article{haghjoo2026specsr,
  title   = {Learning to See Sharper: A Physics-Informed Artificial Intelligence
             Framework for Super-Resolving Galaxy Spectra},
  author  = {Haghjoo, Aryana and Hemmati, Shoubaneh and Mobasher, Bahram and others},
  journal = {The Astrophysical Journal},
  year    = {2026},
  eprint  = {2603.18357},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.GA}
}
```

## License

MIT — see [LICENSE](https://github.com/aryana-haghjoo/specsr/blob/main/LICENSE).
