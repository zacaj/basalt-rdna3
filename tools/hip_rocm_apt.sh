#!/usr/bin/env bash
# Installs ROCm from AMD's apt repo on Ubuntu 24.04, for one GPU architecture: what a HIP build needs (a GitHub runner or a
# container), or what a release archive needs to run. No GPU or kernel driver is needed to build. Run as root or with passwordless sudo.
#
#   tools/hip_rocm_apt.sh                     build packages (ROCM_VERSION=10.2, HIP_ARCH=gfx1100)
#   tools/hip_rocm_apt.sh --runtime-only      what a user of a release archive installs

set -euo pipefail

ver=${ROCM_VERSION:-10.2}
arch=${HIP_ARCH:-gfx1100}
sudo=()
[[ $(id -u) == 0 ]] || sudo=(sudo)

packages=("amdrocm-blas$ver-$arch")
if [[ ${1:-} != --runtime-only ]]; then
    packages+=("amdrocm-blas-dev$ver" "amdrocm-runtime-dev$ver" g++ cmake ninja-build python3 git)
fi

"${sudo[@]}" apt-get update -q
"${sudo[@]}" apt-get install -y -q --no-install-recommends ca-certificates curl gnupg

"${sudo[@]}" mkdir -p -m 0755 /etc/apt/keyrings
curl -fsSL https://stable.repo.amd.com/rocm/gpg/packages.gpg |
    "${sudo[@]}" gpg --dearmor --yes -o /etc/apt/keyrings/amdrocm.gpg
"${sudo[@]}" tee /etc/apt/sources.list.d/amdrocm-stable.sources >/dev/null <<EOF
Types: deb
URIs: https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/
Suites: stable
Components: main
Architectures: amd64
Signed-By: /etc/apt/keyrings/amdrocm.gpg
EOF

"${sudo[@]}" apt-get update -q
"${sudo[@]}" apt-get install -y -q --no-install-recommends "${packages[@]}"

[[ ${1:-} != --runtime-only ]] || exit 0

# AMD's apt repo has no rocWMMA, rocPRIM or hipCUB package. All three are header only, so take them from the source of the
# release (rocm-libraries tag therock-10.2) and write the version headers CMake would have generated.
commit=8faffed0f978198ccf6fcfbd57e8db6afc83f35f
include=/opt/rocm/core-$ver/include
paths=(projects/rocwmma/library/include projects/rocprim/rocprim/include projects/hipcub/hipcub/include)
src=$(mktemp -d)
git -C "$src" init -q
git -C "$src" remote add origin https://github.com/ROCm/rocm-libraries
git -C "$src" sparse-checkout set "${paths[@]}"
git -C "$src" fetch -q --depth 1 --filter=blob:none origin "$commit"
git -C "$src" checkout -q FETCH_HEAD
for path in "${paths[@]}"; do "${sudo[@]}" cp -r "$src/$path/." "$include/"; done

# version_header TEMPLATE OUTPUT NAME=VALUE...
version_header() {
    local template=$1 output=$2 pair script=()
    shift 2
    for pair; do script+=(-e "s/@${pair%%=*}@/${pair#*=}/"); done
    sed "${script[@]}" "$src/$template" | "${sudo[@]}" tee "$include/$output" >/dev/null
}
version_header projects/rocwmma/library/include/rocwmma/internal/rocwmma-version.hpp.in rocwmma/rocwmma-version.hpp \
    rocwmma_VERSION_MAJOR=2 rocwmma_VERSION_MINOR=2 rocwmma_VERSION_PATCH=2
version_header projects/rocprim/rocprim/include/rocprim/rocprim_version.hpp.in rocprim/rocprim_version.hpp \
    rocprim_VERSION_NUMBER=400800 rocprim_VERSION_MAJOR=4 rocprim_VERSION_MINOR=8 rocprim_VERSION_PATCH=0
version_header projects/hipcub/hipcub/include/hipcub/hipcub_version.hpp.in hipcub/hipcub_version.hpp \
    hipcub_VERSION_NUMBER=400700 hipcub_VERSION_MAJOR=4 hipcub_VERSION_MINOR=7 hipcub_VERSION_PATCH=0 \
    HIPCUB_CCCL_VERSION_NUMBER=200802 HIPCUB_CCCL_VERSION_MAJOR=2 HIPCUB_CCCL_VERSION_MINOR=8 HIPCUB_CCCL_VERSION_PATCH=2
rm -rf "$src"
