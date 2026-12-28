## How upstream is integrated: merge (since 2026-12-27)

`upstream/main` (jesdga95/basalt) is **merged** into `zac`; `zac` is no longer rebased onto it.  A replay makes every integration
resolve the fork's whole commit history again (297 commits by 2026-12-27), and `rerere` only covers hunks that reappear unchanged.
A merge resolves each conflicting file once, against the last merged upstream commit.

To integrate: on a new branch off `zac`, `git merge upstream/main` with `merge.conflictStyle=diff3`, rebuild with
`./build.sh -j 12 -- -k 0`, then:

- check that `#if`/`#endif` still balance: upstream splits files, and a fork hunk carried into a new file can leave its guard behind;
- look for upstream files the merge added with no HIP branch, and audit the gfx1100 images for empty kernels
  (`__CUDA_ARCH__ >= 800` bodies compile to nothing);
- check the files upstream deleted and the fork changed (modify/delete conflicts) for HIP code that has to move;
- run ctest, and compare logprobs and bench speeds with the build before the merge.

Merges so far: 2026-12-27, upstream `f38916900` (904 commits past `3033a4906`); the pre-merge tip is tag `zac-pre-2026-12-27`.

History: up to 2026-12-23 the fork was kept as a plain rebase.  The last replay put 155 fork commits onto upstream `3033a4906`
(pre-rebase tip: tag `zac-pre-2026-12-23`); upstream's new Blackwell-only code (TMA, mbarrier, block-scaled MMA, clusters,
`cp.async.bulk`, two-card tensor TP2) was guarded or stubbed per site so each falls back to the previous path.  The list with RDNA3
potential is in `TODO.md`, the test state in `KNOWN_FAILING_TESTS.md`.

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
