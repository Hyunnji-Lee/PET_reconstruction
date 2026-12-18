#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
conda_env="${CONDA_ENV:-brainweb-pet}"

root="${EXPERIMENT_ROOT:-runs/experiments/measurement_adjoint_pilot}"
data_root=data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm
split_root="$root/count_splits"

if [[ ! -f "$split_root/manifest.json" ]]; then
  conda run --no-capture-output -n "$conda_env" python -u scripts/training/prepare_measurement_count_splits.py \
    --data-root "$data_root" --out "$split_root" --input-fraction 0.8 --heldout-fraction 0.2 \
    --seed 62419 --validation-repeats 5 --splits train validation
fi

for seed in 2027 2028; do
  common=(--data-root "$data_root" --count-split-root "$split_root" --epochs 20 --batch-size 16 \
    --learning-rate 2e-4 --weight-decay 1e-4 --base-channels 32 --activity-scale 6 \
    --source-noise-std 1 --osem-iterations 10 --osem-subsets 6 --input-fraction 0.8 \
    --heldout-fraction 0.2 --flow-steps 8 --seed "$seed")
  teacher="$root/A_seed${seed}/best.pt"
  if [[ ! -f "$teacher" ]]; then
    conda run --no-capture-output -n "$conda_env" python -u scripts/training/train_measurement_fm.py \
      --arm A "${common[@]}" --run-dir "$root/A_seed${seed}"
  fi
  bank="$root/bank_seed${seed}"
  if [[ ! -f "$bank/manifest.json" ]]; then
    conda run --no-capture-output -n "$conda_env" python -u scripts/training/build_measurement_sensitivity_bank.py \
      --data-root "$data_root" --count-split-root "$split_root" --teacher "$teacher" \
      --out "$bank" --steps 8 --times 0.125 0.375 0.625 0.875 \
      --input-fraction 0.8 --heldout-fraction 0.2
  fi
  for arm in B C D; do
    if [[ ! -f "$root/${arm}_seed${seed}/last.pt" ]]; then
      conda run --no-capture-output -n "$conda_env" python -u scripts/training/train_measurement_fm.py \
        --arm "$arm" "${common[@]}" --bank-dir "$bank" --run-dir "$root/${arm}_seed${seed}"
    fi
  done
done

for seed in 2027 2028; do
  for arm in A B C D; do
    run="$root/${arm}_seed${seed}"
    out="$run/evaluation_validation"
    if [[ ! -f "$out/summary.json" ]]; then
      conda run --no-capture-output -n "$conda_env" python -u scripts/evaluation/evaluate_measurement_fm.py \
        --checkpoint "$run/best.pt" --data-root "$data_root" --count-split-root "$split_root" \
        --out-dir "$out" --split validation --draws 16 --ode-steps 16 --repeats 5 --seed 7813
    fi
  done
done

conda run --no-capture-output -n "$conda_env" python -u scripts/evaluation/summarize_measurement_adjoint_pilot.py --root "$root"
