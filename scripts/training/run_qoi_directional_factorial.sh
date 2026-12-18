#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
conda_env="${CONDA_ENV:-brainweb-pet}"
root="${EXPERIMENT_ROOT:-runs/experiments/qoi_directional_factorial_v2}"
data_root=data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm
metric="$root/metric"

if [[ ! -f "$metric/manifest.json" ]]; then
  conda run --no-capture-output -n "$conda_env" python -u scripts/training/build_qoi_directional_factorial_bank.py --out "$metric"
fi
conda run --no-capture-output -n "$conda_env" python -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="complete", "Metric bank is incomplete"' "$metric/manifest.json"

for seed in 2027 2028; do
  for method in baseline static gt_adjoint teacher_static adjoint; do
    run="$root/${method}_seed${seed}"
    if [[ ! -f "$run/last.pt" ]]; then
      common=(--data-root "$data_root" --run-dir "$run" --source-noise-std 1
        --base-channels 32
        --osem-iterations 10 --osem-subsets 6
        --activity-scale 6 --epochs 30 --batch-size 32 --learning-rate 2e-4 --weight-decay 1e-4 --seed "$seed")
      if [[ "$method" == baseline ]]; then
        conda run --no-capture-output -n "$conda_env" python -u scripts/training/train_conditional_fm.py "${common[@]}"
      else
        mode="$method"
        [[ "$method" == gt_adjoint ]] && mode=gt-adjoint
        [[ "$method" == teacher_static ]] && mode=teacher-static
        conda run --no-capture-output -n "$conda_env" python -u scripts/training/train_conditional_fm.py \
          "${common[@]}" --qoi-metric-dir "$metric" --qoi-metric-mode "$mode"
      fi
    fi
  done
done

for seed in 2027 2028; do
  for method in baseline static gt_adjoint teacher_static adjoint; do
    run="$root/${method}_seed${seed}"
    out="$root/evaluation_${method}_seed${seed}"
    if [[ ! -f "$out/evaluation_config.json" ]]; then
      conda run --no-capture-output -n "$conda_env" python -u scripts/evaluation/evaluate_cfm_posterior.py \
        --checkpoint "$run/best.pt" --data-root "$data_root" --split validation \
        --max-repeats 5 --samples-per-observation 16 --ode-steps 16 --readout pixel --save-images \
        --seed 7813 --out-dir "$out"
    fi
  done
done

conda run --no-capture-output -n "$conda_env" python -u scripts/diagnostics/summarize_qoi_directional_factorial.py --root "$root"
