#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
[[ "$CONDA_DEFAULT_ENV" == newenv && "$(uname -s)" == Linux ]] || {
  echo 'Open WSL and run: conda activate newenv'; exit 1; }
# Same locks as the earlier studies, so two jobs never share the GPU.
exec 7>/tmp/hamformer_original_studies.lock
flock -n 7 || { echo 'Another HAMFormer study is running. Stop it first.'; exit 2; }
exec 8>/tmp/hamformer_pems04_extension.lock
flock -n 8 || { echo 'Another PEMS04 run is active. Stop it first.'; exit 2; }
exec 9>/tmp/hamformer_pems04_run.lock
flock -n 9 || { echo 'Another PEMS04 run is active. Stop it first.'; exit 2; }
mkdir -p logs
exec > >(tee -a logs/run.log) 2>&1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -B -u run.py
