# Influenza surveillance reconstruction with neural SIRS models

Code for **Type-specific reconstruction gains from environmental inputs in influenza surveillance time series** by Xudong Ding, Huidong Cheng and Xinzhu Meng.

This project uses lagged weather and air-quality inputs to reconstruct weekly surveillance series for influenza A(H1N1), A(H3N2) and B. Type-specific neural networks estimate weekly transmission rates from four preceding weeks of environmental observations and calendar terms. Independent SIRS systems are integrated with daily RK4 steps and fitted by local multiple shooting to 309 weekly Hong Kong observations from 2014–2019.

## Reproduce the reported comparisons

Run the following command from the repository root with Python 3.10 or later. It uses the standard library and requires no downloads or model training.

```bash
python revision/verify.py
```

The [analysis guide](revision/README.md) maps the derived results to Table 2, Figures 7 and 8, and the supplementary sensitivity analyses. It also explains how to regenerate seven figures from these summaries. The original training workflow below requires separate inputs.

## Installation

Use Python 3.10 and install the core dependencies:

```bash
python -m pip install -r environment/requirements-core.txt
```

Primary training uses CUDA-enabled PyTorch 2.1.2 and float64 arithmetic. Choose a PyTorch build compatible with your GPU. The Conda configuration is in `environment/environment.yml`. Additional interpretation dependencies are listed in `environment/requirements-interpretation.txt`; symbolic regression also requires Julia.

## Data

Obtain surveillance, weather and air-quality data from the official providers listed in [data/README.md](data/README.md). That guide describes the required input columns, directory layout and preprocessing conventions. This repository includes derived fit summaries. Obtain the underlying observations from the providers. Model checkpoints and processed observation series are excluded.

## Usage

Run commands from the repository root, replacing the example paths with your local directories.

### Preprocess data

```bash
python scripts/preprocess.py --raw-root /path/to/raw-data --output-dir /path/to/processed-data
```

### Fit the primary model

```bash
python scripts/train.py --artifact-dir /path/to/processed-data --output-dir results/primary_seed0
```

The model settings are defined in `configs/primary.json`. Select an output directory that does not already exist.

### Run comparisons and interpretation

```bash
python scripts/analyse.py compare-weather --help
python scripts/analyse.py shap --help
```

See [docs/WORKFLOWS.md](docs/WORKFLOWS.md) for available tasks and their inputs. Add `--show-command` to inspect a command without executing it.

## Repository structure

- `revision/`: derived fit summaries, numerical checks and figure scripts.
- `scripts/`: preprocessing, training and analysis entry points.
- `src/SIRS_PINN_v2/`: models, numerical solvers and analysis implementations.
- `configs/`: model settings and analysis protocols.
- `environment/`: dependency specifications.
- `tests/`: command-line entry-point tests.
- `docs/`: workflow instructions.
- `data/`: data acquisition and input-format instructions.

## Tests

Run the entry-point and configuration-forwarding tests:

```bash
python -B -m unittest discover -s tests -v
```

Numerical model tests are in `src/SIRS_PINN_v2/tests/` and require the numerical dependencies.

## Licence and citation

The original software and accompanying documentation are released under the [MIT License](LICENSE).

Copyright (c) 2026 Xudong Ding.

If you use this code, please cite the accompanying manuscript. Citation metadata are provided in [CITATION.cff](CITATION.cff). Third-party datasets and dependencies remain subject to their respective terms.
