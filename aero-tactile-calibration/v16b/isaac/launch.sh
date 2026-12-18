#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname "$0")/.."
: "${OMNI_KIT_ACCEPT_EULA:?Confirm the applicable Isaac Sim terms before using this script}"
mkdir -p logs/kit train dev aggregate test stress ckpt
exec 9>logs/isaac.lock
flock -n 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python}" -Bu isaac/orchestrate.py "$@"
