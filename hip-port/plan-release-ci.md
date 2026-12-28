# HIP build and release on GitHub Actions

Decisions (2026-12-24): users install ROCm themselves, gfx1100 only, Linux x64, a release per `v*-hip.*` tag.
Upstream's workflows are disabled in the GitHub UI, not deleted: `cmake/requirements.cmake` reads `release.yml`.

## Pieces
- `tools/hip_rocm_apt.sh`: AMD's apt repo plus the ROCm 10.2 build packages (Ubuntu 24.04). Used by the workflow and for local tests.
- `.github/workflows/hip.yml`: build through `build.sh` (one model list), smoke test, package. Branch pushes keep an artifact; tags also publish a release.
- `build.sh`: `CMAKE_CONFIGURE_ARGS` passes extra configure flags.
- `tools/package_release.py`: platform `linux-x64-gfx1100`.
- README: how to download and run.

## Verification (no push needed)
1. In an `ubuntu:24.04` container: install script, `build.sh`, package.
2. In a second clean container with only the user's runtime package: unpack, every library resolves, `basalt --help` runs.
3. Run the container-built binary on the 7900 XT under the GPU lock.
4. After the user pushes: watch the workflow run, then a test tag.

## Lint and tests (added 2026-12-26)
`hip.yml` also runs upstream's lint, Python, web and `cpu`-labelled C++ tests; a release needs all of them.
Left out: the file length limit (the HIP kernels exceed it), two Python tests that depend on it or on upstream's
README model table, and two C++ tests from `KNOWN_FAILING_TESTS.md`.

## Not covered
- GPU tests, other GPUs, Windows.
