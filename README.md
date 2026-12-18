# BrainWeb PET reconstruction experiments

This repository contains the code for conditional flow matching (CFM) PET reconstruction experiments, including the quantitative/boundary comparison and directional-adjoint ablations.

## Reproducibility status

The source code and experiment protocols are provided here. **The repository does not include BrainWeb source/processed data, trained checkpoints, or cached metric banks.** The main comparison also needs a pre-trained calibration teacher checkpoint. These assets are large and are not created by cloning this repository. See [the asset checklist](docs/code_layout.md#required-external-assets) for the expected files and provenance notes.

The recorded development environment was Python 3.10.16, PyTorch 2.0.0, NumPy 1.26.4, SciPy 1.15.3, pandas 2.2.3, matplotlib 3.10.0, netCDF4 1.7.4, and torch-radon 1.0.0. Training and projection require a CUDA GPU. `scripts/setup/install_torch_radon.sh` describes the CUDA 11.8 build used in the original environment; adjust its CUDA architecture for your GPU before using it elsewhere.

## Install

Create an environment with the pinned Python packages, then install/build the compatible torch-radon extension:

```bash
conda create -n brainweb-pet python=3.10.16 -y
conda activate brainweb-pet
conda install pytorch==2.0.0 pytorch-cuda=11.8 mkl=2023.1.0 intel-openmp=2023.1.0 -c pytorch -c nvidia -y
python -m pip install -r requirements.txt
```

Then build the pinned torch-radon extension:

```bash
bash scripts/setup/install_torch_radon.sh
```

The PyTorch command follows the official [PyTorch 2.0.0 CUDA 11.8 installation](https://pytorch.org/get-started/previous-versions/) instructions. MKL and Intel OpenMP are pinned to the versions used by the working environment; newer MKL builds caused an undefined-symbol error with PyTorch 2.0 here. `requirements.txt` also pins setuptools below 81 because the PyTorch 2.0 extension builder imports `pkg_resources`. The torch-radon build script defaults to the `brainweb-pet` conda environment and can be pointed at another environment with `CONDA_ENV=your-env`. Its CUDA extension build targets compute capability 8.6, matching the original RTX A6000 setup; change `TORCH_CUDA_ARCH_LIST` and the architecture edit in the script for another GPU.

Check the installation before running an experiment:

```bash
python -c "import torch, torch_radon, numpy, scipy, pandas, matplotlib, netCDF4; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch_radon.__version__)"
```

## Data and checkpoints

The BrainWeb source files and the preprocessing steps are documented in [docs/data_preparation.md](docs/data_preparation.md), including which stages can be regenerated from this repository and which historical source builder is still missing.

Place prepared datasets under `data/processed/` with the expected directory names:

- `brainweb_pet2d_torchradon128_count20_split1622_lesion12mm` (training and original split)
- `brainweb_pet2d_validation60_torchradon128_count20` (expanded validation)
- `brainweb_pet2d_test60_torchradon128_count20` (optional held-out evaluation)

Each prepared dataset must include `model_split_manifest.json`, `dataset_manifest.json`, `projection_matrix.pt`, and the per-case phantom/count files referenced by its manifest. The main A/B/C/D experiment additionally requires the train-only teacher at `runs/experiments/qoi_time_structure/A_seed2027/best.pt`. The directional-adjoint experiment requires its teacher and metric bank as described in its protocol. Do not put private or licensed data in a public repository; follow the BrainWeb data terms and provide users with the appropriate acquisition instructions instead.

Dataset construction entry points are in `scripts/data/`. The processed-data builders require the original BrainWeb inputs and produce large files; they are not part of the quick start.

## Reproduce the main comparison

The commands below run the main four-arm, two-seed training protocol and its validation evaluation. They need the data and teacher assets listed above, two CUDA devices visible as physical GPUs 0 and 3, and a clean output directory. They will take substantial GPU time.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python scripts/training/run_qoi_boundary_contrast.py --root runs/experiments/qoi_boundary_reproduction --prepare
```

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python scripts/training/run_qoi_boundary_contrast.py --root runs/experiments/qoi_boundary_reproduction --launch
```

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python scripts/evaluation/evaluate_qoi_boundary_experiment.py --root runs/experiments/qoi_boundary_reproduction --jobs 2 --gpus 0 3
```

Seeds are fixed to 2027 and 2028 in the protocol. Evaluation uses seed 7813. The prepare step records its resolved configuration and input hashes under the run directory. For a single existing checkpoint, the lower-cost evaluation entry point is `scripts/evaluation/evaluate_cfm_posterior.py`; run it with `--help` to see its required arguments.

## Configurations and reported results

- `configs/qoi_boundary_contrast.json`: recorded main-comparison protocol and reported settings.
- `configs/qoi_directional_factorial.json`: directional/adjoint ablation protocol and summary.
- `configs/baseline.json`: frozen baseline protocol.
- `docs/`: method, evaluation, and limitation notes.

The JSON files under `configs/` document the reported experiments; they are not a substitute for the generated `protocol.json`, checkpoint, and asset hashes from a specific run. See the corresponding result document for each reported number and its run-level config/provenance. The main results and limitations are summarized in [docs/main_and_adjoint_results.md](docs/main_and_adjoint_results.md).

## Outputs and repository hygiene

Generated datasets, checkpoints, logs, and run outputs belong under `data/` and `runs/`; these paths are excluded by `.gitignore`. Source code, configs, and documentation are intended for version control. Do not commit generated checkpoints or datasets unless their size and redistribution terms have been reviewed.
