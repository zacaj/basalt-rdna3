# Plan: rebase `zac` onto `upstream/main`

**Superseded (2026-12-27): upstream was merged, not rebased.** See "How upstream is integrated" in
[README.md](README.md).  Kept for the conflict analysis.

Status: for review, 2026-12-27.  Not started.

## Size

| | 2026-12-23 integration | now |
|---|---|---|
| upstream commits | 501 | 898 (to 7336e21b0) |
| fork commits replayed | 155 | 295 |

A trial merge (a lower bound for a rebase, which meets conflicts commit by commit) has 110 conflicted files: `qwen4exp`
19, `mistral5` 17, `museglimmer` 16, `src/kernels` 15, `include/basalt` 8, `tools/convert` 5, `serve/engine` 4, others
26.  Upstream adds 216 files under `src/` and `include/`, 55 of them `.cu` / `.cuh`, and deletes or renames 12.

## Method (as in `hip-port/README.md`)

`zac` = `upstream/main` plus the fork's commits: `git rebase` on a new branch with `rerere` on, the old tip tagged.

## Phases

0. **Prepare.**  A clean tree (another session's uncommitted files committed or set aside by their owner).  Pin the
   upstream commit.  Tag `zac-pre-2026-12-27`.  From the old build, record: full `ctest` with failure output, next-token
   logprobs and greedy text for each model in the default `MODELS` (harness: `~/tmp/llama-ab/basalt-gemmmove/`), and
   `bench.py` `code` / `code-25k` for each.
1. **Replay** onto the pinned commit.  Where upstream rewrote a file the fork changed, take upstream's and re-apply the
   HIP change, noting each dropped change in `TODO.md`.
2. **Build and audit.**  `./build.sh -j 12 -- -k 0`; new Blackwell-only code guarded or stubbed per site; every gfx1100
   image checked for empty kernels (a `__CUDA_ARCH__ >= 800` body compiles to nothing without a trap).
3. **Verify** against phase 0: `ctest` against `KNOWN_FAILING_TESTS.md`; outputs compared (upstream may change bits:
   each difference explained); no model more than 2% slower.  Every `--kv` value of each path loads.
4. **Then** what was waiting: Glimmer KV streaming ([plan-glimmer-kv-stream.md](plan-glimmer-kv-stream.md)), and the
   Q4_K route refitted to upstream's Glimmer files.

Phases 1-3 keep `zac` untouched until the new branch passes.

## At risk

- **Q4_K Glimmer** is the fork's alone and sits in files upstream rewrote.
- **The shared prompt GEMM** (`DenseGemm`, steps 1-3 of its plan): upstream has 2 commits on `qwen4exp/prefill/gemm.cu`
  and 23 on `mistral5/prompt.cpp`.
- **Speed work** tied to upstream's old layout (one optimization was dropped last time).

## Open questions

- **Branches.**  A rebase rewrites `zac`, and `origin/zac` would need a force push, which this repo forbids.  Keep the
  result under a new branch name on origin (and point the NAS at it)?
- **Timing.**  Upstream moves fast; the longer the wait, the bigger the replay.
- **Order.**  Finish the small open items first (shared prefill step 5), or rebase first so they are written once on
  upstream's files?  I would rebase first.
