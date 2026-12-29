# HIP / RDNA3 - test status

State of the C++ test targets on the HIP build (`./build.sh`, gfx1100 / 7900 XT), as of the rebase onto upstream `e43be87c4`
(2026-12-18).  The whole tree builds (`./build.sh` exits 0).  GPU tests need the card: run them under the lock,
e.g. `llm sh 15 -- ctest -R <name> --timeout 300` from `build-hip/`.

## After the 2026-12-27 upstream merge (f38916900)

New failures that no model in use reaches, noted for later:

| test | why |
|---|---|
| `exl3_gpu_parity`, `exl3_band_pair_parity`, `exl3_rows_parity`, `dec_moe_parity_a3b_exl3` | new upstream EXL3 `v8_dev` cases; no EXL3 pack in use |
| `prefill_moe_combine_peer_test` | two-card path |
| `dec_moe_parity_kq` | the "peer math" (two-card) rows differ (31 lines, seen 2026-12-28; a build from that morning gives the same counts); every other row is bitwise equal |
| `vision_layer_stream_test` | new upstream vision path, not looked into |
| `q8_wide_window_test` | `q8mma` sliced pairs (the engine refuses `q8mma` on HIP) and `wgemm::q8_planes` (`invalid argument`; only hy4flash and dense call it) |
| `ds41_prefill_index_parity` | new upstream position-independence check; HIP runs the same index kernel as before the merge |
| `museglimmer_skip_resume` | prints `skip: no pack` and is counted as failed |
| `museglimmer_forward` with the Q4_K pack | 1 check: `a prompt cut one row before its end: the same logits bits as in one call` (prompt windows are not bit-identical to other widths; same with `BASALT_GLIMMER_PROMPT16` 0 or 1, 2026-12-28) |
| `museglimmer_draft` with the Q4_K pack | 12 checks: `every logit matches the regular blocks at lookup width N` (17-64), then the path's draft ids and confidences (2026-12-28, TODO.md) |
| `museglimmer_skip_resume` with the Q4_K pack | 4 checks: `the first read stopped after the chunks it had started (1024)` (2026-12-28, TODO.md) |
| `museglimmer_batch_draft` with the Q4_K pack | aborts: `the KV pool has no room for 256 positions`; with `BASALT_GLIMMER_MMQ=0` it runs further and fails batch-against-alone bit checks (2026-12-28, TODO.md) |
| `museglimmer_kv_state` with the Q4_K pack | runs past the 300 s ctest timeout (2026-12-28, not looked into) |
| `museglimmer_attn_w4a4` with the Q4_K pack | aborts (2026-12-28, not looked into) |
| `museglimmer_attn_parity`, `museglimmer_attn_decode_parity` | upstream's merged `attn_mma_kernel` gives a row 1-3 other bits alone than in a 4-row group (SWA cases, `the same bits alone`); within 0.4% of FP64. `glimmer-q4k`, which decodes on the flash kernel, matches the old build bit for bit |

`elastic_array_test` skips upstream's two full-card blocks on HIP (`BASALT_TEST_FILL_CARD=1` runs them): on 2026-12-28 both runs of
it with squint's X server on the card hung that server's queues.

`ds41_vision_reserve_test` fills the card too (down to 8 MiB free) and is skipped on HIP the same way: on 2026-12-28 two
full GPU resets happened while it ran.

Left out or skipped on HIP by the merge (unported or not the same bits there): `gdn_fold_parity` (the fold is off, `fold_rule` returns false),
`gdn_rec_window_parity`, `tp_decode_parity` / `tp_decode_graph` (two cards), the screened panel selection in `mistral5_sdsa_parity`, the
`q8mma` block of `cuda_launch_test`.

## Full suite, 2026-12-25 (default `MODELS`)

429 run.  Known failures: 11 `museglimmer_*` (table below), `pdl_order_museglimmer`, `qsa_scores_parity`, and 6
`inkling2_*` GPU tests (inkling2 section at the end).  `dec_moe_parity_kq` hit the 300 s timeout once in the full run and
passed alone in 10 s.

After the drafter and Glimmer work the same day (427 run, the two `museglimmer_vision_*` GPU tests left out): 18
failed, all on that list but `convert_tests` (it expected `Q5_K` to be refused; fixed, passes).  The two left out
pass when run alone against a pack with a vision tower.
`inkling2_dflash2_parity` passes now (FP4 head test skipped on HIP).  The pytest suites did not run: `.venv` has no
`pytest` (`uv sync --group test`).

## After the 2026-12-23 upstream integration (501 upstream commits replayed under the fork)

Full `ctest -j1` run: 398 ran, 21 failed before the fixes below.  Fixed in the integration: `mistral5_kernels_parity` + the `idx_scores` parts of `mistral5_sdsa_parity`
(decode stage now uses `__fmul_rn`/`__fadd_rn` like upstream's rewritten wide stage: clang's HIP `-ffp-contract=fast` fused them), `model_layering` (comments).

| test | status |
|---|---|
| `mistral5_sdsa_parity` | passes since the gfx11 WMMA attend (2026-12-24, DONE.md); `test_attend_stress`'s fp8 "rows no worse than chunked" clause is skipped on HIP (one kernel body for both) |
| `museglimmer_kv_nvfp4_parity` | 2 old (decode NVFP4 rows alone == together) + 15 new `prompt staged == inline`: HIP's `attn_prompt` runs `attn_decode` and never writes the staging planes (`written_ok`), so the TMA staging checks cannot hold |
| `museglimmer_glue_parity` | `rows alone kv 0 window 2048 pos 5000 rows 16` (old, 1 check) + `wrapped path` (same byte, new) |
| `museglimmer_split_test` | `stq_decode_scratch_bytes scales with batch window rows` (old failure, unchanged) |
| `museglimmer_{vision_pack,forward,draft,batch_draft,kv_state,attn_w4a4}` | "no Muse Glimmer pack": skipped without a pack (reported Failed) |
| `museglimmer_stq_{dense,prompt}_parity` | abort: STQ kernels are stubs on HIP |
| `native_expert_parity --lead-peer` | 4 failures: needs two like cards (the box has the 7900 XT + an iGPU) |
| `pdl_order_museglimmer` | needs `cuobjdump` (no HIP form) |
| `qsa_scores_parity`, `dec_moe_parity_kq` (timeout) | as listed before the integration (`mmvq_multi_parity` passes since 2026-12-24) |

## Known failing (investigated)

| test | status | priority |
|---|---|---|
| `gqa_window_parity` | **passes** (2026-12-24, all checks, plus a causal decode width-invariance check) | - |
| `window_gemm_parity` | **passes** (2026-12-24): NVFP4 and the sliced F8 shapes (>64 KiB LDS) are skipped on AMD | - |
| `dec_moe_parity_kq` | **passes** (10 s, all bitwise equal); history below | - |

### `dec_moe_parity_kq`

**The hang is fixed.**  `dm_experts_any` (dec_moe_experts.cuh) was a real function call in the HIP build; `dm_test_kernel` then never
finished (waves cycling through the item loops, 148 B/lane of scratch for the call's stack, 248 VGPRs; any `printf` in the kernel
changed the codegen and made it finish, which is how to tell).  `__forceinline__` on it fixes it.  Only `dm_test_kernel` and the peer
card's kernel call `dm_experts_any`; the single-card path calls `dm_experts<TG, TD>`, which was never affected.  Root cause inside the
call-ABI codegen (flat-addressed `DmShared&`, barriers in the callee) not pinned down.

With the hang gone the test runs in ~10 s: 912 checks bitwise equal, and these differ:
- **peer math** (the persistent kernel against the grouped reference) differed, by about 1 ulp (max rel 2e-7) in 10-50 % of the
  columns, for the layers whose down type is 7 (Q5_1): layers 0, 11, 12, 13 (`12/7`, `22/7`, `18/7`, `21/7`), and only for the entries
  of a group's tail chunk of exactly 2 (the `n == 2` branch of `dm_down_item`: groups of 2, and the last 2 of the group of 8).
  **Cause: FP contraction.**  The reference `native_down_multi_kernel` and `dm_down_item` both call `row_dot_multi<TD, 2, true>`, but the
  reference with a compile-time `KC` (unrolled) and the persistent kernel with the looped form, and clang (`-ffp-contract=fast` is
  its HIP default) fuses the multiply-adds differently in the two (valid roundings, so only the "same bits whichever kernel runs"
  contract breaks).  **Fixed (2026-12-18):** `-ffp-contract=off` on `iq_kernels.cu` and the nine translation units that compile
  `dec_moe_prelude.cuh` (`CMakeLists.txt`, `BASALT_HIP_NO_CONTRACT_SOURCES`, added in the deferred HIP retag step).  All of them are needed:
  with only `iq_kernels.cu` and `dec_moe.cu` changed, the fused-VRAM stages went from 3 mismatches to 44.  Speed: no measurable cost.
  Whole tree with `-ffp-contract=off` against stock, served through `serve.server` with `configs/basalt-qwen4-35b-a3b-iq3_xxs.json`
  (spec 4), `bench.py` prompts, 4 alternating rounds x 3 timed samples each: code 177.2 vs 176.7 tok/s (B/A 0.997), prose 121.9 vs
  121.4 tok/s (0.996); run-to-run sd is 4-7 tok/s, so the 0.4 % gap is noise.  (A one-sample shakedown showed -9 %, also noise.)
  Peer math went from 11 mismatches to 1.
- **one whole output row differs** (peer math layer 7 `18/6`: 2560 of 99840; `fused VRAM` / `VRAM kind 2 / 3` at layer 13 `T=3 (20 groups)`:
  2560 of 64000; which layers and Ts hit it depends on the random groups the test draws).  Not garbage: every column of one
  entry's row is off by 1e-5..6e-4 relative.  **Cause found:** that entry's *gate/up* values differ by about 1 ulp from the reference
  (about half of its 640 gate and up values, e.g. gate[0] `13.6243896` vs `13.6243887`), which flips one q8_1 rounding in the hidden
  vector and shifts the whole down projection.  The reference runs `native_gu2_kernel<18, 18, 80>` for this layer (two rows a
  warp, explicit `__fmaf_rn(d, f, acc)`), while `dm_test_kernel` runs the test's `gu2 = false` path, `row_dot_multi`, whose
  `s[c] += S::apply(...)` (`apply` returns `d * sumi`) matches the explicit fma only when the compiler fuses it.  On NVIDIA nvcc's
  contraction makes them bit-identical, which is what the "gu2 rows: the same bits" comments rely on; under the HIP default
  (`-ffp-contract=fast`) they matched here too (layer 7 was bit-exact in the stock build), and `-ffp-contract=off` un-fuses
  `row_dot_multi` and breaks that match in rare entries.  **Fixed (2026-12-18):** the `Split` types whose `apply` is `d * sumi` (IQ2_XXS/XS/S, types 18, 19, 21, 23, IQ4_NL, MXFP4,
  Q2_0) now spell out `apply_df(w, x, iqs, d, f)` (the same pair as `Fmt2<TY>` in `gu2.cuh`) and `row_dot_multi`, the down
  kernel and `dec_moe_share` accumulate through `split_acc<S>` (`__fmaf_rn(d, f, acc)`), so those rows no longer depend on
  compiler fusion and equal the gu2 kernels' bits.  Types without `apply_acc` (Q5_1 and the K-quants) still rely on the
  compiler; the `-ffp-contract=off` flag stays for them (without it, with the pinning, the Q5_1 peer-math/fused-VRAM mismatches
  return: 912 equal).  Result with both: `dec_moe_parity --kq` 931 equal, 168 differ, all of them tail/combine below.
- **tail / combine** (`tail T=1|3|8`, `combine, no wait | own wait | own wait (landing late)`): **Fixed (2026-12-18).**  Not host-memory
  visibility: the outputs differed by about 1 ulp.  `native_moe.cu`'s `combine`, `dm_combine_kernel` and `dm_combine4_kernel` each
  accumulated `sum += row * weight`, and clang fused it differently in each kernel; the sums now use `__fmaf_rn(row, weight, sum)`
  (what nvcc's contraction gives).  `dec_moe_parity --kq` is now all bitwise equal (1100 of 1100) and the test passes.
- The `--a3b-kq` variant is not built on HIP: it drives the TMA expert copy ("the TMA path is not built for this device").

## Skipped by the test itself (exit 77, "device not covered")

`dense_tc_parity`, `mid_chain_parity`, `mid_chain_hold`, `mid_chain_hold_abort`: the fused kernels need more shared memory than
gfx11 has, so the tests skip and the unfused kernels run.

## Not built on HIP (not applicable to RDNA3; the registration is wrapped in `if(NOT BASALT_BACKEND STREQUAL "HIP")`)

| test | why |
|---|---|
| `host_registration_test` | CUDA driver VMM API (`cuMemGetAccess`) |
| `mtp_rows_parity` | CUDA conditional graph nodes |
| `red_control` | the NVIDIA compute-sanitizer over-read control |
| `fp8_gemm_test`, `moe_mxfp8_test`, `hc_fp8_mix_ref_parity`, `mmvq_mx_parity` | Blackwell FP8 / MXFP8 paths (trapped on AMD) |
| `dec_moe_parity_nvfp4`, `dec_moe_parity_a3b`, `dec_moe_parity_a3b_mxfp8` | NVFP4 / MXFP8 experts |
| `dec_moe_parity_a3b_kq` | drives the TMA expert copy: no TMA on AMD |
| `dec_moe_peer_tile_parity` | the peer card's window kernel asks for more than 64 KiB of shared memory ("moe tile smem: invalid argument") |
| `mid_chain_parity_a3b` | needs 101 KB of shared memory a block |

## Passing after the rebase

`gdn_chunk_parity`, `expert_tier_grow_test`, `conversation_transfer_test`, `prefill_cancel_stream_sync_test`.  The first needed `cp.async`
routed through `ptx_compat.cuh`; the two `--wrap` tests wrap `hip*` symbols under HIP because the shim renames the calls.

## Triaged 2026-12-18 (found by a `ctest -R moe` run)

- `moe_ffn_parity`: the tile MoE kernels request more dynamic shared memory than gfx11's 64 KiB (`moe tile smem: invalid argument`).
  Gated on HIP.
- `moe_mxfp8_tile_parity`: GPU hardware exception in `xt::gate_up_kernel<46, 2048, ...>` (58,752 B group segment; no MXFP8 on RDNA3).
  Gated on HIP.
- `moe_fp4_tma_test`: `cuTensorMapEncodeTiled is unavailable` (TMA).  Gated on HIP.
- `prefill_fused_moe_test`: **fixed**: the kernel body in `moe_fused.cu` was behind `__CUDA_ARCH__ >= 800`, which HIP never defines, so it compiled empty and the output stayed 0xff (NaN) while `available()` still said true.  The guard now also accepts `__HIP_DEVICE_COMPILE__`; fused matches MMQ (rel RMS 3e-5).  Other files with the same guard (`grep -rl "__CUDA_ARCH__ >= 800" src`) were not checked.

## Silent-empty kernels (2026-12-18)

clang defines no `__CUDA_ARCH__` under HIP, so a body behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= N` compiled to nothing and
the kernel launched, did nothing and raised no error (this is what made `prefill_fused_moe_test` return NaN).  Every such guard that wraps a
kernel body (15 sites in the `native_mmvq_*`, `iq_kernels_mma`, `dense_*`, `mid_chain`, `moe_fused_iq_*` files, plus the `dense_tc_*` /
`qsa_mid` wrappers) now has an `#elif defined(__HIP_DEVICE_COMPILE__)` branch with `BASALT_HIP_BODY_UNPORTED()` (`__builtin_trap()`,
defined in `hip_shim/cuda_runtime.h`), so launching one aborts and the GPU fault report names the kernel.  Not touched: guards around
helper definitions (a HIP caller fails to compile), one-line hints (`cp_async_commit/wait`, prefetch, `griddepcontrol`), and guards that
already have an `#else` or a HIP branch.  A full `ctest -j1` run with this in place: 271 of 340 pass, 69 fail; the failures are not
triaged except that the six `q80_vhead` / `q6k_head` / `q5k_head` / `q80_proxy` / `i8p_head` / `mmvf_multi` parity tests fail the same
way with and without the trap (they run the unported wide-mma kernels and were failing silently before).  List: `ctest --rerun-failed`.

## Full-suite triage, 2026-12-18 (`ctest -j1`: 271 of 340 pass, 69 fail; classified from the failure messages only, none investigated yet)

Grouped by what the output says.  "Gate" means the test is not applicable to RDNA3 and can be skipped/gated the way the earlier ones were.

**A. Hardware feature RDNA3 lacks (candidates to gate):** `shared-memory opt-in failed` / `smem: invalid argument` (needs more than 64 KiB LDS):
`gqa_attn_parity`, `gqa_far_parity`, `dense_kv_k8v5_parity`, `window_gemm_parity`, `q6k_vhead_5120_parity`, `q80_vhead_parity`,
`qsa_dec_attn_parity`, `bf16_chunk_test`, `qwen4_mx8_prefill_parity`, `fp4_dense_tma_test`, `prefill_fp4_test`.  TMA / tensor map
(`FP8 TMA descriptor`, `tensor map for`): `hc_fp8_mix_parity`, `fp8_a8_gemm_test`, `i8p_head_parity`, `i8_gemm_epilogue_test`.  Thread-block
clusters: `gdn_seg_split_parity`, `dec_gdn_parity`, `gdn_head_split_parity`.  Self-declared unsupported: `hc_fused_parity` ("does not run on this
device"), `qsa_prompt_attn_parity` ("refused the pools"), `batch_graph_memory_test` ("no graph is kept"), `exl3_gpu_parity` ("exl3 dequantizer:
invalid argument"), `prefill_fused_iq_test` ("v1-covered pairs must stay supported when v2 is off").

**B. Kernel aborts (GPU exception or memory fault; some may be the new `BASALT_HIP_BODY_UNPORTED` trap, which is the intended loud failure):**
`qsa_prompt_union_parity`, `cls_encoder_parity`, `pool_encoder_parity`, `dense_ops_parity`, `peer_tile_parity`, `mmvq_wide_parity`,
`q6k_vhead_parity`, `qsa_two_pass_parity`, `qsa_verify_attn_parity`, `prefill_fused_refusal_test`, `prefill_hc_up_mix_q_test`, `kv_q4_parity`
(memory access fault: worth looking at first, it is not a trap), `qsa_seg_parity` (also "scores: 645 differ").

**C. Numeric mismatches (the interesting ones; some are probably the same FP-contraction/accumulation-order class fixed for dec_moe):**
`mmvq_multi_parity` (Q8_0 4x2048 1007 differ), `iq_multi_parity` (IQ2_XXS, 32 outputs differ, ref rel 3e-5), `shared_expert_parity` (975 of 2048),
`mmvf_multi_parity`, `q5k_head_parity`, `q6k_head_parity`, `q80_proxy_parity`, `q80_screen_parity`, `qsa_scores_parity`, `qsa_dec_fused_parity`
(4 k codes), `qsa_dec_fused_fp4_parity` + `_split` (720 windows), `qsa_front_parity`, `hc8_parity`, `dm_table_put_parity`, `silu_parity` (44 M of
2^32 inputs), `e4m3_producers_test` (gdn_recurrence yq), `prefill_hc_up_mix_test`, `prefill_mmq_mxfp4_test`, `prefill_mmq_tiles_test`
(`-nan`, "WRITES be[yond]"), `native_expert_parity_glm5next` (width invariance), `ple_win_parity`, `ple_key_rows_parity`, `gqa_window_parity` (known).

**D. Host-side / CPU-only failures (no GPU kernel involved; suspicious for the rebase rather than RDNA3):** segfaults in
`conversation_snapshot_test`, `prompt_split_state_test`, `expert_cache_segmented_test`, `expert_cache_seg_start_test`, `kv_arena_test`,
`expert_tier_test`; `elastic_array_test` (`std::length_error`), `path_utf8_test`, `pdl_order` (python exception).  These are the first thing to
check: they should behave the same on any backend.

### Group A gated (2026-12-18)

Not registered on HIP any more (executables still build, run them by hand if wanted): `gqa_attn_parity`, `gqa_far_parity`, `dense_kv_k8v5_parity`,
`window_gemm_parity`, `q6k_vhead_5120_parity`, `q80_vhead_parity`, `qsa_dec_attn_parity`, `bf16_chunk_test`, `qwen4_mx8_prefill_parity`,
`fp4_dense_tma_test`, `prefill_fp4_test` (shared memory over 64 KiB); `hc_fp8_mix_parity`, `fp8_a8_gemm_test`, `i8p_head_parity`,
`i8_gemm_epilogue_test` (TMA / tensor maps); `gdn_seg_split_parity`, `dec_gdn_parity`, `gdn_head_split_parity` (clusters); `hc_fused_parity`.
Note that gating `window_gemm_parity` and the gqa tests drops coverage of kernels that RDNA3 does run at smaller shapes (a 4-warp F8 /
smaller-window variant would be a real test).  Not gated because the message does not say it is an RDNA3 limit, to be looked at with B/C:
`qsa_prompt_attn_parity`, `batch_graph_memory_test`, `exl3_gpu_parity`, `prefill_fused_iq_test`.

`gqa_attn_parity` run by hand: only "decode kernel bits against the frozen hashes: DIFFERENT" fails (NVIDIA hashes).  The
"first N prompt rows differ in a longer call" checks that `prompt_wmma_kernel` (gfx11) failed pass since 2026-12-25: a
group of 16 cells a row sees only partly is now done with VALU fma (an fp16 WMMA is an ulp off when a zero operand meets a
nonzero one, so masked keys' V leaked into the last bit).

`q80_vhead_parity` is registered on HIP again since 2026-12-24 (its only >64 KiB kernel was the two-tile wide pass, which
HIP no longer takes); while gated it had hidden a corrupted Q8_0 head (DONE.md).

## Group D findings (2026-12-18)

**Fixed: `vmm.cpp` (HIP) `release_range` and `release` fell off the end of a `bool` function** (UB; clang ran on into the next code, a double release
of the page group, heap corruption).  Segfaults in `elastic_array_test` / `expert_tier_test` / `KvArena` teardown are gone; both tests pass now.

**Fixed (workaround): ROCm wipes released VMM pages asynchronously, and a `hipMemCreate` that reuses them before the wipe is done loses data.**
(The first diagnosis, "a pageable device-to-host `hipMemcpy` from VMM memory is stale", was wrong: pinned copies only looked right because they are
slower.)  Standalone repro, no basalt code: two adjacent ranges written by a kernel, the first unmapped and `hipMemRelease`d, the second read back
by a kernel: 8-11 of 200 cycles had 0.6-2 MiB of the OTHER range zeroed; unmapping without releasing: 0 of 200.  A memset right after fresh
mappings lost parts in 136-172 of 200 cycles when each cycle's pages had been freed and re-created; a pause after the release makes both 0.
The pause needed grows with what was freed: 0.5 ms for 8 MiB, 20 ms for 128 MiB, ~50 ms for 256 MiB, ~100 ms or more for 512 MiB (about 5 GB/s,
with a rare tail).  Not SDMA, not L2 write-back scope, not the copy path (a kernel readback sees the same).  ROCm 7 from `~/opt/rocm`
(`.info/version` 10.2.0), kernel 7.3.6, gfx1100.  Live effect before the workaround: any shrink that releases pages followed by a grow could hand
the new KV pages back zeroed over what had just been written (the KV floor/reservoir path keeps pages and avoids it).  `vmm.cpp` now keeps a
"wipes done" time: a release adds bytes / 2 GB/s to it, and `hipMemCreate` waits for it plus one 10 ms margin (until 2026-12-22 the
10 ms was added per released 2 MiB page, which stalled a prompt's tier reclaim ~55 s after a 10 GiB lend), so nothing waits unless pages were released
a moment ago.  Cost: a grow right after a big shrink waits (about 0.5 s per GiB released); `kv_arena_test` takes 7 s instead of 0.3 s because it
frees and re-maps a lot.  Fixed by it: `expert_cache_segmented_test`, `kv_arena_test`, `expert_tier_test` (flaky).
On kernel 7.3.9 (2026-12-22) neither a standalone repro (8 MiB - 4 GiB, no wait at all) nor `kv_arena_test`,
`expert_tier_test` or `expert_cache_segmented_test` with the wait disabled showed any loss; the wait is kept.
Not fixed at the source: report to ROCm / amdgpu (the kernel should make a new allocation wait for the wipe fence of pages it reuses).

**Fixed: `cudaMemcpy2D` / `cudaMemcpy2DAsync` returned `invalid argument` for a pitched copy whose rows span several mappings of a VMM range**
(a KV snapshot save, `conversation_snapshot_test` "save a layer"; 576 rows at a 96 KiB pitch).  The shim's wrappers halve a rejected pitched copy
until the runtime accepts each block (until 2026-12-28: one 1D copy per row, ~27 us each).  `conversation_snapshot_test`, `prompt_split_state_test`
and `vmm_copy2d_test` pass.

**Group D, the rest (2026-12-18):** `path_utf8_test` fixed (an atomic distro's `/home` is `/var/home`; the test compared an unresolved path with
the resolved one).  `pdl_order` gated on HIP (it reads SASS with `cuobjdump`).  **Still failing: `kv_q4_parity`**: steps 1-4 pass, step 5
(`kv_append_fp4_bf16 ... VRAM, host, staging`) takes a GPU "Memory access fault ... Page not present" on a plain heap address (`0x55db...`), i.e. a
kernel is handed pageable host memory; that needs HMM/XNACK (or the test should register/map its host pool).  Not investigated further.

## Full-suite status after the group A/D work (2026-12-18, second run): 279 of 320 pass, 41 fail, none new

Group 1 of the remaining numeric mismatches, looked at but not fixed: `mmvq_multi_parity`, `iq_multi_parity`, `shared_expert_parity`, `q5k_head_parity`,
`q6k_head_parity`, `mmvf_multi_parity`, `q80_proxy_parity`, `native_expert_parity_glm5next`.  An experiment with `-ffp-contract=off` on every
`native_mmvq*.cu` (and `q5k_head.cu`) fixed all of the Q4_K and Q6_K rows of `mmvq_multi_parity` (those were the T-dependent fusion difference again) and
took its FAIL lines from 42 to 30 and `shared_expert_parity`'s from 3 to 2, but changed nothing in `iq_multi_parity` (112 FAIL lines either way; ref
rel ~3e-5, so only the bits differ), the two head tests, `mmvf_multi`, `q80_proxy` or `glm5next`.  Not committed: the decode matmul speed cost of
the flag on these kernels was not measured.  What still fails there is therefore not (only) contraction: Q8_0 at T>=4, Q6_K "short", IQ4_XS at T>=2 and
the Q8_0 one-column edge cases of `mmvq_multi_parity` need a look at which kernel each column count selects (`native_mmvq.cu` `native_mmvq`,
`native_mmvq_wide`, the tiled Q6_K launch), and the head/proxy tests run the wide-mma kernels that are `__CUDA_ARCH__`-guarded (now trapping).

**Speed of that `-ffp-contract=off` on the `native_mmvq*.cu` family + `q5k_head.cu` (2026-12-18, serve path, `basalt-qwen4-35b-a3b-iq3_xxs.json`, 4 alternating rounds x 3 timed runs per prompt):**
code 179.8 -> 175.5 tok/s (B/A 0.976, sd ~6), prose 121.3 -> 120.0 (0.990, sd ~3).  About 1-2.5 %, borderline against the noise, for a gain that is
test-only (Q4_K / Q6_K rows of `mmvq_multi_parity`), so it was not adopted; the remaining `mmvq_multi_parity` rows are not contraction anyway.

**Fix for the T-dependent mismatch in the mmvq family (2026-12-18): `BASALT_FP_NOCONTRACT` (`#pragma clang fp contract(off)`, in `hip_shim/cuda_runtime.h`) at the top of
the K-quant / small-format dot helpers (`q3/q4/q5/q6_q8_dot*`, `q2_q8_dot`, `iq4_xs_q8_dot`, `small_q8_dot*`, `q80_scale`) and of the `Traits::apply` bodies in
`native_mmvq_multi.cuh`.**  The difference was inside the helpers (the same expression fused differently in different `NCOLS` instantiations), not at the accumulating
add: pinning only that add with `__fadd_rn` made `mmvq_multi_parity` worse (55 FAIL lines from 42).  Result: Q4_K, Q5_K and Q6_K (regular sizes) of
`mmvq_multi_parity` are now bitwise equal to the one-column call.  Still failing there: Q8_0 at T>=4 and its MMA edge cases, Q6_K "short" (n_in not a multiple of 256),
IQ4_XS at T>=2; these take other kernels (tiled/wide/MMA).  Speed on `basalt-qwen4-35b-a3b-heretic-q5_k_m.json` (Q4_K/Q5_K/Q6_K, serve path, 4 alternating rounds, the first
round dropped as a cold start): code 153.8 -> 156.7 tok/s, prose 113.1 -> 113.8: no cost.  (The whole-TU `-ffp-contract=off` earlier cost 1-2.5 % on the iq3 config.)

## Group 1 follow-up (2026-12-19): `iq_multi_parity`, `mmvq_multi_parity`, `shared_expert_parity` now pass; six tests gated because they hang the GPU

**Fixes (all the same class: clang fused `a + b * c` differently between template instantiations / kernels that must agree bitwise).**  Pragmas were not
always honoured (the backend can still fuse across inlined code), so the fixes that stuck use explicit `__fmaf_rn` / `__fmul_rn` / `__fadd_rn`:
- `iq_multi_parity`: the old per-column `vec_dot_*_q8_1` path (split-format types) now fuses `d*sumi` into the accumulate like the new kernels' `split_acc`
  (`BASALT_FP_CONTRACT` in `iq_kernels_vecdot.cuh`; the macros moved to `include/basalt/kernels/fp_contract.hpp` so CUDA builds define them too).
- Q8_0 at T>=4 (`mmvq_multi_parity`): `q80_fma` (one explicit fma) in `small_q80_body` and, through `SmallTraits<Q80Block,8>::acc`, in the generic multi kernel.
- IQ4_XS at T>=2: `__fmul_rn`/`__fadd_rn` through the whole dot + accumulate in `iq4_xs_q8_dot` and `IQ4XSTraits` (`acc`).
- Q6_K "short" (`native_mmvq_staged.cuh`): the staged kernel keeps the four per-warp partial sums in registers, so the compiler fused a dot's multiply into the fold
  `t += acc[v]`; the one-column kernel goes through shared memory and cannot.  The fold now uses `__fadd_rn`.  (Found by disabling the staged kernel: all T passed.)
- `shared_expert_parity` passes as a side effect.  Still failing in group 1: `mmvf_multi_parity`, `native_expert_parity_glm5next`, and the head/proxy tests below.

**GPU hangs, not just failures.**  `mmvq_wide_parity` hung for 30+ minutes and `q6k_vhead_parity` for minutes when run; killing them produced a compute-ring
timeout (`ring comp_1.0.1 timeout`, victim `squint`) and, with the second, a MODE1 GPU reset with VRAM lost (`Failed to evict process queues`) that took the
desktop down.  They run the wide-MMA kernels whose bodies are `__CUDA_ARCH__ >= N`-guarded (now `BASALT_HIP_BODY_UNPORTED()` = `__builtin_trap()`), and a trap
there evidently hangs instead of faulting on gfx1100.  **Gated on HIP** (`cmake/tests_runs_kernels.cmake`): `mmvq_wide_parity`, `q80_screen_parity`,
`q6k_vhead_parity`, `q5k_head_parity`, `q80_proxy_parity`, `q6k_head_parity`.  Every HIP GPU test now also gets a 300 s `TIMEOUT` (`basalt_gpu_test` in `CMakeLists.txt`).
**Unported bodies now fail cleanly (2026-12-20).**  `BASALT_HIP_BODY_UNPORTED()` is no longer `__builtin_trap()` (which hangs gfx1100) but a store to the unmapped address
`0xDEAD0000 + (line << 12)`: the HSA runtime prints `Memory access fault by GPU ... on address 0x...` and aborts (exit 134), the kernel log gets a `[gfxhub] page fault`
for the process, and nothing hangs.  The address encodes the source line of the marker (`grep -n "BASALT_HIP_BODY_UNPORTED()"`).  `hip_unported_fault_test` (HIP only,
forks a child that launches a marked kernel) checks the abort and the message.  Still open: ~19 bodies need a port, and a real model that reaches one now dies at it
instead of producing silently wrong output or hanging; only the iq3 MTP and Q5_K_M configs have been smoke-tested.
`dec_moe_parity --kq` is NOT implicated (no kernel-log entry at its run times).

## Full-suite status after the 2026-12-20 work: 289 of 305 run tests pass, 16 fail (list below), 10 NVIDIA-only tests DISABLED

**Build flag.**  About 25 translation units (`native_bf16.cu`, the mmvq family, ...) were built with clang's `-ffast-math`, which reassociates and drops `x + 0.0f`;
nvcc's `--use_fast_math` does neither.  `BASALT_FAST_MATH_FLAG` is now the nvcc-equivalent subset on HIP (`-fgpu-flush-denormals-to-zero
-fno-hip-fp32-correctly-rounded-divide-sqrt`).  Fixed by it: `mmvf_multi_parity`, `ple_win_parity`, `ple_key_rows_parity`.  Speed on iq3 / Q5_K_M: neutral
(code 1.000 / 0.978, prose 0.996 / 0.990, sd 2-7 %).  Also fixed: `silu_parity` (`silu_quotient` used `expf`, its contract is `__expf`), `dm_table_put_parity`
(the test's legacy-stream `cudaMemset` raced the non-blocking stream; now `cudaMemsetAsync` on it), `hc8_parity` (hipBLAS bf16 GEMM is 3-4e-5 off the double
reference, tolerance 1e-4 on AMD), `qsa_prompt_attn_parity` (formats the device refuses or that need NVFP4 are reported SKIPPED).

**DISABLED on HIP (`basalt_gpu_test_nvidia_only`, "Not Run (Disabled)"): kernels that need NVIDIA-only PTX and trap:** `qsa_prompt_union_parity`,
`cls_encoder_parity`, `pool_encoder_parity`, `peer_tile_parity`, `qsa_two_pass_parity`,
`prefill_fused_refusal_test`, `prefill_hc_up_mix_q_test`, `qsa_seg_parity`.

`qsa_verify_attn_parity` is registered on HIP again since 2026-12-24 and passes all 20 cases: its INT8 two-row packets
differed from the rows alone because an fp16 WMMA is off by 1 ulp when a zero operand meets a nonzero one, and past a
shorter row's end P = 0 met the longer row's V.  V is now zeroed per lane past each row's own entries.

**Still failing (16), by what they look like:**
- NVFP4, no RDNA3 path (gate): `qsa_dec_fused_fp4_parity`, `qsa_dec_fused_fp4_split_parity`.
- MXFP4 mmq returns NaN (maybe a real e8m0-scale bug): `prefill_mmq_tiles_test` (mxfp4 rows), `prefill_mmq_mxfp4_test`.
- Fused vs two-step differ bitwise (likely the matrix-core emulation's accumulation order, not bit-matchable): `prefill_hc_up_mix_test` (bf16, T >= 33),
  `qsa_scores_parity`, `qsa_dec_fused_parity` (int8), `gqa_window_parity` (int8 vs the fp16 path), `e4m3_producers_test` (gdn yq).
- Pageable host memory handed to a kernel (needs HMM/XNACK or a mapped pool): `kv_q4_parity`.
- HIP graph-capture failure behaviour: `batch_graph_memory_test` (4 checks).
- Others: `prefill_fused_iq_test` (v1 pairs refused on HIP), `exl3_gpu_parity` (grouped GEMM far off the double reference), `native_expert_parity_glm5next` (iq1_s clamp).

**Update (2026-12-20, later): known-failing / gated by decision.**  NVFP4 pair `qsa_dec_fused_fp4_parity`, `qsa_dec_fused_fp4_split_parity`: DISABLED (NVIDIA-only).
MXFP4 and EXL3 are TODO items (`hip-port/TODO.md`, "Formats not working yet"): `prefill_mmq_mxfp4_test` and `exl3_gpu_parity` are DISABLED with the
`known_failing` label (`basalt_gpu_test_hip_known_failing`); `prefill_mmq_tiles_test` skips its mxfp4 rows on HIP.

## Status 2026-12-20 evening: 4 of 299 run tests fail (plus 14 DISABLED: 10 NVIDIA-only + the NVFP4 pair + `prefill_fused_iq_test`, `batch_graph_memory_test`, and the `known_failing` MXFP4/EXL3 tests)

Fixed since the section above: `prefill_fused_iq_test` (the v1/v2 fused native kernels do not exist on AMD: DISABLED as NVIDIA-only), `batch_graph_memory_test` (HIP
instantiates a graph without taking device memory, so the test's "no memory" injection never fails: DISABLED, driver difference), `kv_q4_parity` (the test's host
pools were pageable `std::vector`s: now `cudaHostRegister`ed, the NVFP4 append check passes), `native_expert_parity_glm5next` (IQ1_S's old vecdot was missing
`BASALT_FP_CONTRACT`), `qsa_scores_parity` (`idx_dot4`: one explicit fma chain for the four scorers).

**Still failing (all "fused kernel vs the separate kernels, bitwise"; not yet root-caused):**
- `qsa_dec_fused_parity` (int8): `qsa_dec_kv_post` vs separate rope/norm/quantize/pool: 1 k code and 5840 pooled values differ.  The fused body re-implements
  `native_qsa.cu`'s norm and `native_rope.cu`'s rotation with explicit IEEE helpers.
- `gqa_window_parity`: the int8 window attention is not bitwise the fp16 path on the decoded cache (14 of 14 windows; widths and segments are bitwise).
- `prefill_hc_up_mix_test`: the fused bf16 gr_up_mix differs from the two steps from T = 33 (matrix-core accumulation order is the suspect).
- `e4m3_producers_test`: only gdn_recurrence's fused int8 quantize (`yq`) differs from `i8::quantize` of its y16.
Tried and ruled out for these four: the fast-math subset (no effect either way), and exactly-rounded division in every TU (`-fno-hip-fp32-correctly-rounded-divide-sqrt` dropped:
same four fail), so it is not the `__fdiv_rn` shim (`(a)/(b)`).

**All raw `__builtin_trap()` sites converted (2026-12-20).**  The ~230 `__builtin_trap();` replacements of NVIDIA-only PTX (mbarrier, cp.async.bulk, fences, mma.sync, ...)
in 40 files, and `BASALT_PTX_ONLY`, now use `BASALT_HIP_BODY_UNPORTED()` (store to the unmapped `0xDEAD0000 + line*4096`, then `__builtin_unreachable()` so the
dead PTX asm behind a marker is still never emitted).  An mbarrier wait spinning in other waves is the likely reason `mmvq_wide_parity` hung under the old trap.  Full suite
unchanged afterwards (same 4 failures), `hip_unported_fault_test` passes, iq3 smoke decode fine.


## e4m3_producers_test: fixed

`gdn_out_norm_token_kernel`'s I8 instantiation differed from the Half one by 1 f16 ulp on ~1 element in 10^6 (sigmoid gate only): clang regrouped the inlined sigmoid divide with the multiply chain per instantiation. Fix: the value is computed by one `__noinline__` `gate_norm_val` (HIP only) with explicit `__fmul_rn`. Same trick may help the other 3 fused-vs-separate failures.


## qsa_dec_fused_parity: fixed

Two causes: (1) rope `a*c - z*s` fused to fma differently in the fused and separate kernels, now explicit `__fmul_rn`/`__fsub_rn`/`__fadd_rn` in `native_qsa_indexer_body.inc`, `qsa_dec_fused_body.inc`, `native_rope.cu`; (2) `__fdiv_rn`/`div_rn` on HIP was a plain `/`, which is approximate in the fast-math TUs, so the fused k quantize diverged from `kv_q8.cu`. The shim's `__fdiv_rn` is now rcp + one fma correction (exact for normal operands). Remaining failures: `gqa_window_parity`, `prefill_hc_up_mix_test`.


## gqa_window_parity: fixed (workaround, root cause not found)

The scratch partials (`{max, sum, acc}` per row/head/block) showed the first difference in the running max, i.e. the QK score, so the staged query tile differed. Bisecting `decode_mma_kernel`: the fp16 instance (`burst`) loads the queries with the float4 path, int8/nvfp4/host-split instances with the scalar path; on HIP those two produce query tiles that differ in the last bits (ruled out: explicit `__fmul_rn`, `__floats2half2_rn`, K staging, contraction, the K/V decode). Fix: on HIP every instance takes the float4 path (CUDA unchanged). Both paths are near the double reference; which one is "right" was not established, so the underlying difference is still unexplained.


## prefill_hc_up_mix_test: fixed (test relaxed on AMD, not a kernel bug)

The "two steps" reference is `Gemm::bf16_w`, which is hipBLAS on AMD; its accumulation order is not the fused kernel's, so bitwise equality (check 1) and equal hashes (check 4) cannot hold. The fused kernel is the more accurate one against the double reference (check 2: max abs 1.7e-7 vs 2.9e-7). On AMD the test now compares the fp32 rows to 1e-5 of the largest value and skips the 16-bit images and the hash comparison. Same reasoning as `hc8_parity`'s relaxed GEMM tolerance.

## MXFP4 mmq: fixed (supersedes the MXFP4 notes above)

Not an E8M0 scale bug: the HIP/WMMA branch of the MMQ function table (`mmq.cuh`, the `#if` branch before the `mma.sync` one) had cases for IQ4_NL and NVFP4 but none for MXFP4, so `default:` returned null load/dot/write-back functions and the kernel wrote nothing (the NaN was the test's sentinel). Added the MXFP4 case; `prefill_mmq_tiles_test` (mxfp4 rows no longer skipped) and `prefill_mmq_mxfp4_test` (re-enabled) pass. Only `exl3_gpu_parity` remains `known_failing`.

## exl3_gpu_parity: fixed

(1) `exl3_dequant.cuh`'s tile is 128 x 129 floats = 66,048 B, over gfx11's 65,536 B of LDS, so the launch failed ("invalid argument", the test exited); on HIP the padding column is dropped (`kDqRow = kHad`). (2) The shim had only the signed `__dp4a(int,int,int)`; EXL3's `mul1` codebook calls the unsigned overload, so bytes >= 128 were read as negative and every non-PAIR1 EXL3 product was garbage (rel error 30-1000). Added the unsigned overload to the shim. Full suite after the change: 301 of 301 pass. No test is `known_failing` any more.

## prefill_fused_iq_test: v1 fused IQ kernels ported (opt-in, slower than MMQ)

The v1 `native_kernel` (and its device helpers) now compile and run on HIP: the body's `__CUDA_ARCH__ >= 800` guard also accepts `__HIP_DEVICE_COMPILE__` (the int8 `mma.sync`, `cp.async`, `ldmatrix` wrappers already had HIP emulations), `ASTAGES` is 2 on HIP (4-deep ring needs ~78 KiB; gfx11 has 64) and only the WW=2 item shape is used (WW=4 plus IQ2_S's codebook is 68 KiB). `prefill_fused_iq_test --no-timing` passes: fused vs FP64 matches MMQ's own error (rel RMS 1.4e-2) and fused vs MMQ is 7e-5 to 2.4e-4. The v2 kernels stay unported (99 KiB), so pairs that need v2 (e.g. IQ4_XS gate/up with Q8_0 down) are skipped on AMD.

**Not worth using on RDNA3:** the timing part shows the fused path 3-6x slower than MMQ (e.g. 8192 tokens x top 10 over 512 experts: MMQ 28 ms vs fused 123 ms, IQ3_XXS/IQ4_NL), so `native_supported` returns false on HIP unless `BASALT_FUSED_IQ_HIP=1` (the test sets it). The kernels are only the correctness/test path there.

## prefill_fused_refusal_test, prefill_hc_up_mix_q_test: enabled for the parts AMD can run

Both were NVIDIA-only because they drive FP8/NVFP4/MXFP8 tensor-core paths gfx1100 does not have (they faulted on the unported marker). On HIP `prefill_hc_up_mix_q_test` now runs only its int8 half (`gr_up_mix_q`, via the int8 MMA emulation) and `prefill_fused_refusal_test` drives only the fused int8 path's stale-slot refusal; the FP8, NVFP4 and MXFP8 halves are skipped. Both pass.

## DeepSeek (deepseek41) tests on HIP: 22 of 22 pass

`build.sh` now builds qwen4exp + deepseek41 (the only models compiled or tested on HIP so far; qwen35, qwen35moe, hy4flash, inkling2, ernie55, gemma4, glm5next, mistral5 have never been built here). deepseek41 compiled without errors; the tests:
- `ds41_router_parity`, `ds41_attn_index_parity`: only their "frozen hash" checks (the bits of the CUDA kernels they replaced) failed; skipped on HIP, every reference-based check passes.
- `ds41_attn_out_parity`: the grouped `wo_a` kernel (`attn_out_grouped.cu`) was not bitwise the native mmvq for Q5_K/Q6_K. Same FP-contraction class as before: the file is now `BASALT_FP_NOCONTRACT` with explicit accumulation (`F::acc`: `__fadd_rn` for Q5_K/Q6_K, one explicit fma for Q8_0, as `native_small_q80_kernel` does). The MXFP8 cases (type 46) are skipped on HIP: `mx_mmvq_grouped_kernel` has no AMD body (its tensor-core body is `__CUDA_ARCH__ >= 800` only), so a real MXFP8 `wo_a` does not run on AMD yet.
- Missed raw `__trap();` calls (my earlier conversion matched only `__builtin_trap();`): the `#else` ones now use the faulting marker on HIP (`native_mmvq_mx.cu`, `expert_tile.cuh`, `expert_tma.cuh`, `sampler_greedy.cuh`, `nvfp4_grouped_mma.cuh`, `hc8_gr.cu`, `qsa_select_cluster.cuh`). The `#elif __CUDA_ARCH__` ones already had a HIP marker branch after them; `sampler_split.cuh`'s `k > kSelMax` is a genuine runtime assert and stays.

## Mistral 5 (mistral5) on HIP: `mistral5_kernels_parity` and `mistral5_vision_test` pass

Build with `MODELS="qwen4exp;deepseek41;mistral5" ./build.sh` (mistral5 is not in `build.sh`'s default list). What it took:
- Shim: `cudaStreamCaptureStatusActive`, `cudaEventRecordDefault`, `cublasGemmStridedBatchedEx`, an empty `cuda_pipeline.h`. `moe_ring.cu`'s L2 prefetch and `sdsa.cu`'s ldmatrix / bf16 MMA go through `ptx_compat.cuh`.
- `stream_step`: the single-row path is a cluster-of-8-blocks kernel (no clusters on gfx11); on HIP every row takes `step_rows_kernel` (a block of 8 x 128 threads a row, documented to give the same bits). The cluster kernel is a faulting stub there.
- `gdp_scan_prompt_kernel` (TMA bulk copies + mbarriers): a HIP version stages 8 rows at a time with plain loads and block barriers; the arithmetic and order are the CUDA kernel's (output 1.5e-7 / state 9e-7 against FP64). 3.3 ms for 2048 rows x 24 heads vs 2.2 ms for the non-prompt scan, so this path is not faster than the plain scan on AMD.
- `sdsa.cu`'s block-scaled e4m3 MMA (Blackwell): two fp16 k16 WMMA steps on exactly widened e4m3 operands (same products, the sums in fp16-MMA order).
- The MXFP8 dense/grouped mmvq (`native_mmvq_mx.cu`, which the Mistral head screen and DeepSeek's MXFP8 `wo_a` use): bodies enabled on HIP via `mx_mma.cuh`'s fp16/bf16 k16 products on the WMMA emulation; loads without the cache-streaming / L2-size hints. `ds41_attn_out_parity` now runs its MXFP8 cases again and passes.
Still on the unported marker: `nvfp4_grouped_mma.cuh` / `expert_tile.cuh` / `expert_tma.cuh` (the NVFP4 and MXFP8 expert tiles). `mistral5_vision_parity` needs a model and has not been run.

## MXFP8 prefill product (`prefill::mxfp8`) on gfx1100: `moe_mxfp8_test` passes

`src/prefill/moe_mxfp8.cu` now runs on HIP (it was a Blackwell `mxf8f6f4` MMA, trapped): `mma_mxfp8` widens E4M3 (and, for the W4A8
product, E2M1 codes in bits 5..2) to fp16 exactly, does the k32 step as two fp16 WMMA k16 steps with fp32 accumulation, and applies the
UE8M0 row/column scales (shuffled from the lanes that hold them) to the k32 partial sum. gfx11 has 64 KiB of LDS, so the W8 kernels use
one 35 KB stage (`kNS = 1`) instead of two; W4 keeps two. Covers dense, gathered, fused (softcapped) SwiGLU, GELU, W4A8, and the
squared-ReLU planes. Mistral 5's `prompt.cpp` calls go through this. Slow v1 (the MXFP4 products run at ~1 TOP/s): the per-MMA scale
shuffles and single buffering are the obvious costs. `moe_mxfp8_test` now registered on HIP (its host side uses a local E4M3 encoder:
the host compiler cannot parse `hip_fp8.h`). `qwen4_mx8_prefill_parity` stays gated (needs a model/other shared memory).

## inkling2 on HIP (2026-12-24; in the default build's MODELS, so these six fail in a full run)

Built with `inkling2`, the CPU and converter tests pass; `inkling2_tokenizer_test` and `inkling2_checkpoint_round_trip` skip (no
pack). The GPU parity tests fail, investigated only as far as the failure lines:

- `inkling2_kernels_parity`, `inkling2_kv_int8_parity`, `inkling2_kv_nvfp4_parity`: every value within tolerance; the failures are
  bit-identity checks (the frozen NVIDIA hashes; a row alone / any launch bound / a batch against its rows).
- `inkling2_prompt_parity`: all against-CPU and against-decode checks pass; "rows 37.. as a chunk of their own" is not bitwise,
  and it ends on "prefill fp4: smem: invalid argument" (FP4 prefill, unused on AMD).
- `inkling2_experts_parity`: GPU page fault in `experts.cu`'s NVFP4 / MXFP8 tile kernels (the engine keeps them off on HIP).
- `inkling2_dflash2_parity`: "fp4 dense: smem: invalid argument".
