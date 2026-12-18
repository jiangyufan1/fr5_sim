#!/usr/bin/env bash
# Native support for the V16-A and V16-B simulation paths, Linux and GCC.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && "$1" != "--with-mujoco" ]]; then
    echo "Usage: bash source/build.sh [--with-mujoco]" >&2
    exit 2
fi
cd -- "$(dirname -- "$0")"
CXX="${CXX:-g++}"
PYTHON="${PYTHON:-python3}"
build="$(mktemp -d .native-XXXXXXXX)"
trap 'rm -f -- "$build/libsurface_foundation.so" "$build/libstage.so"; rmdir -- "$build"' EXIT
"$CXX" -std=c++17 -Wall -Wextra -O3 -ffp-contract=off -fPIC -shared \
    FR5_Aero/rl/surface_foundation.cpp -o "$build/libsurface_foundation.so"
if [[ "${1:-}" == '--with-mujoco' ]]; then
    # The original ctypes snapshots rely on the MuJoCo 3.3.7 state ABI.
    mj="$("$PYTHON" -B - <<'PY'
from importlib.metadata import distribution
from pathlib import Path
pkg = distribution('mujoco')
if pkg.version != '3.3.7':
    raise SystemExit('Install mujoco==3.3.7 in the interpreter selected by PYTHON.')
root = Path(pkg.locate_file('mujoco')).resolve()
for rel in ('include/mujoco/mujoco.h', 'libmujoco.so.3.3.7'):
    if not (root / rel).is_file():
        raise SystemExit('Missing ' + str(root / rel))
print(root)
PY
)"
    "$CXX" -std=c++17 -O3 -fPIC -shared articulated/dynamics.cpp \
        -I"$mj/include" -L"$mj" "-Wl,-rpath,$mj" -l:libmujoco.so.3.3.7 \
        -o "$build/libstage.so"
    mv -- "$build/libstage.so" articulated/libstage.so
    echo 'Built source/articulated/libstage.so'
fi
mv -- "$build/libsurface_foundation.so" FR5_Aero/rl/libsurface_foundation.so
echo 'Built source/FR5_Aero/rl/libsurface_foundation.so'
