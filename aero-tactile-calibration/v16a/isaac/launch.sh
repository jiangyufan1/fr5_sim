#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OMNI_KIT_ACCEPT_EULA:?Read the applicable NVIDIA terms and configure your own Isaac Sim environment first}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
if [[ $# -eq 0 ]]; then
    set -- ref repeat m25,p25,m50,p50,mp,pm
fi
exec "${PYTHON:-python}" -Bu isaac/orchestrate.py "$@"
