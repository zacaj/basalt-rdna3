## History: how upstream is integrated (since 2026-12-23)

The fork is kept as a plain rebase: `zac` = `upstream/main` plus the fork's commits, no merge commits.  The 2026-12-23 integration replayed
155 fork commits onto upstream `3033a4906` (501 upstream commits) with `rerere` on; the pre-rebase tip is tag `zac-pre-2026-12-23`.
Afterwards upstream's new Blackwell-only code (TMA, mbarrier, block-scaled MMA, clusters, `cp.async.bulk`, two-card tensor TP2) was
guarded or stubbed per site so each falls back to the previous path; the list with RDNA3 potential is in `TODO.md`, the test state in
`KNOWN_FAILING_TESTS.md`.  Dropped in the replay: the exl3 rows WMMA-accumulator optimization (re-port, see TODO).  To integrate again:
`git rebase upstream/main` on a new branch, rebuild with `./build.sh -j 12 -- -k 0`, audit gfx1100 images for empty kernels, run ctest.

# hip-port

Fork-only HIP (ROCm) work that did not survive the merge of `upstream/main` (jesdga95/basalt, from `bd01438b`) into the
fork, because upstream split or rewrote the files it lived in. Each `.patch` is the fork's own change to that file
(`git diff bd01438b main -- <file>`, the fork's `main` before the merge). They do not apply to the merged tree; they are the
reference to port from, one kernel at a time, onto upstream's new layout.

Taken from upstream whole (the fork's HIP and Inkling changes are in `git show main:<file>`, not here):
`src/models/inkling2/**`, `include/basalt/models/inkling2/**`, `src/program/**`, `src/spec/**`, `serve/**`,
`include/basalt/program/options.hpp`, `include/basalt/spec/draft_policy.hpp`.

Merged by hand (HIP kept): `src/vision/*`, `tools/vision/CMakeLists.txt`, `src/kernels/cuda/router.cu`,
`include/basalt/prefill/moe_fp4.hpp`, `include/basalt/kernels/wait_abort.hpp`.

Not merged: the HIP backend in the root `CMakeLists.txt` (`CMakeLists.txt.patch`). Upstream moved the build into `cmake/*.cmake`
and assumes nvcc and Blackwell throughout, so the HIP backend has to be re-added on top of that structure.
