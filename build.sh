#!/usr/bin/env bash
# Configure and build basalt (HIP, 7900 XT) into bin/, plus the server's .venv. Incremental.
#
#   ./build.sh [cmake --build args...]     e.g. ./build.sh -j 8, ./build.sh --clean-first, ./build.sh -v
#
# Default models: qwen4exp (both Qwen4-35B-A3B and Qwen3.8-Flash-Next) and deepseek41. MODELS=all (or a ;-list, see cmake/models.cmake) for others.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
build=${BUILD_DIR:-$root/build-hip}
models=${MODELS:-qwen4exp;deepseek41;mistral5;museglimmer}
rocm=${ROCM_PATH:-$HOME/opt/rocm}

[[ -d $rocm ]] || { echo "build.sh: no ROCm at $rocm (set ROCM_PATH)" >&2; exit 1; }

# the generator of an existing build folder cannot be changed
generator=()
[[ -f $build/CMakeCache.txt ]] || generator=(-G Ninja)

cmake -S "$root" -B "$build" "${generator[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBASALT_BACKEND=HIP \
    -DBASALT_HIP_ARCH="${HIP_ARCH:-gfx1100}" \
    -DBASALT_ROCM_ROOT="$rocm" \
    -DBASALT_MODELS="$models"

cmake --build "$build" "$@"
