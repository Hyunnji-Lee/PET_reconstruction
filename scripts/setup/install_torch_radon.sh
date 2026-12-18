#!/usr/bin/env bash
# Build the pinned upstream projection kernels for the existing pytorch env.
# No PyTorch upgrade. Toolkit is isolated from the environment and system CUDA.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
conda_env="${CONDA_ENV:-brainweb-pet}"
build_root="$(mktemp -d /tmp/fm-radon-build-XXXXXX)"
conda create -y -p "$build_root/cuda" -c nvidia/label/cuda-11.8.0 \
  cuda-nvcc=11.8 cuda-cudart=11.8 cuda-cudart-dev=11.8 libcufft-dev libcurand-dev
git clone https://github.com/matteo-ronchetti/torch-radon.git "$build_root/source"
git -C "$build_root/source" checkout 5796b2a07e3bb0a248430e9a07fb48db5994d4ea
# Restrict build targets to this workspace's A6000; projection kernels unchanged.
conda run -n "$conda_env" python - "$build_root/source/build_tools/__init__.py" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1])
p.write_text(p.read_text().replace('compute_capabilites=(60, 70, 75, 80, 86)', 'compute_capabilites=(86,)'))
PY
CUDA_HOME="$build_root/cuda" TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2 \
  conda run --no-capture-output -n "$conda_env" python -m pip install --no-build-isolation --no-deps "$build_root/source"
echo "Installed into $conda_env. Build directory: $build_root"
