# HIP / RDNA3 port - todo

Profile basis: 2048-token prefill of Qwen4-35B-A3B-IQ3_XXS, `--spec 2 --prefill 512 --kv int8`, `rocprofv3 --kernel-trace --stats`
(now ~927 ms GPU, ~1885 tok/s; was 5.3 s / 360 tok/s).  Rule of thumb agreed: do everything worth 5%+ of prefill, then decode.

## Prefill

- [x] `union_attn_kernel_wmma` (qsa_prompt_union_tile.cuh, int8 pool, GATE/BF variants): 127 -> 37 ms (3172 -> 918 us a call), prefill
  ~1885 tok/s, GPU 927 ms.  Native 16x16x16 F16 WMMA: QK^T with the decoded K tile as A and the resident queries as B, PV with V
  decoded transposed; 32-key stages (queries stay in LDS).  `BASALT_UNION_EMU=1` selects the old kernel.  Not bit-identical (softmax
  order): vs the old kernel on the 2048-token prompt mean|dlogit| 0.30, same top-1 on all 9 rows, and the 8 generated tokens match the
  CUDA build.  Further: P goes through 32 shuffles a 32-key tile and scores through 16 - an LDS round trip may be cheaper.
- [x] `gdn_chunk_kernel_wmma` (gdn_prompt.cu) - done: 112 ms -> 38 ms (BASALT_GDN_FMA=1 = the old FP32 kernel).  Further: a wave per
  16-column tile is serial over chunks (~313 us a call); splitting the keys over waves would add parallelism.
- [ ] `mul_mat_q` (src/prefill/mmq) - ~440 ms, ~43% of prefill GPU; tuning so far: J=112 now runs two x-tiles a warp (-16..20% on that
  tile, bit-identical; J=80 measured slower with it).  Findings: the products, not the weight-tile loads, are ~2/3 of a call (ablation
  with `BASALT_MMQ_ABLATE` 1/2 in mmq.cuh - the call mix changes with routing, so compare per-(type, J) averages); only ~19% of the
  int8 WMMA peak.  Each 16x16 tile pays ~28 VALU (cvt, scale, fma) + 4 dB LDS reads per 2 WMMAs, one block a CU (LDS 53 KiB of 64) with
  barriers between load and compute, so nothing overlaps.  Ideas: halve tile_x per sync (32 KiB blocks -> 2 a CU), prefetch the next
  weight tile into registers during the products, fold dA*dB once per j-tile instead of per element, I=64 tiles.
- [x] Q8 gemm `gemm_amd_wmma_kernel<TM, TN>` (q8_gemm.cu): picks 128x128 / 64x128 / 64x64 tiles so the card fills (a 512-token chunk over a
  2048-row weight was 64 blocks on 84 CUs): 76 -> 67 ms, bit-identical.  It is at ~14% of the int8 peak, for the same reason as MMQ: the
  per-element scale epilogue (cvt + mul + fma per accumulator per 32-K block) costs about as much as the two WMMAs it follows.
- [x] memset fills: not a prefill cost - the 43 ms were two 21 ms start-up zeroings of the expert cache (cache_size.cpp / cache_fill.cpp);
  the 140 fills during prefill total ~1 ms.
- [ ] 4 bf16 products still go to hipBLASLt (K or pointer alignment misses `gemm16_fits`).

## Decode (not profiled yet)

- [~] decode was 50-54 tok/s vs Strata's ~94 (no spec).  Found: HIP's `__byte_perm` is a ~15-op software loop, and the IQ4 table lookup
  (get_int_from_table_16) used it - `native_down_multi_kernel<23>` was 27% of GPU time.  Fixed in two places: the lookup now uses
  `v_perm_b32` (iq_kernels_vecdot.cuh) and the shim redefines `__byte_perm` through `v_perm_b32` (cuda_runtime.h; exact for every selector - a nibble >= 8
  (sign replicate) gets a fix-up after the perm, checked against the PTX semantics on 262M random inputs).  Now 87.5 tok/s, bit-identical logits.  Remaining top (GPU 1.6 s / 128 tok):
  [verify_attn now native WMMA (INT8 path; FP4 path still emulated): 100 -> 30 us, no scratch spill, decode 91.9 tok/s, logit drift 0.12 vs the
  emulated one on prompt c.]  Q6K mmvq multi 12% (31 us x 6283), native_small_q80 11% (15k launches), verify_attn 8% (115 us), hc8_down+up 13% (8.3k launches
  each), native_gu/down<18,21> 12%, bf16 mmvf 7%.  Launch count (~990 a token) is itself worth a look.
- [ ] other kernels still on the emulated m16n8 MMA helpers (`hip_wmma.cuh` mma_m16n8k*): QSA decode attention, gqa_mma, etc.
- [ ] MTP draft chain is off (`cond_off_`, conditional graph nodes unavailable on HIP).
- [ ] trapped Blackwell kernels not yet reached: `gdn_gating_proj` (cluster), `gqa_mma` f16-accumulate MMA, qsa_prompt_union named barriers.

- [ ] Q6K decode (`native_mmvq_multi_kernel<Q6KTraits,2,4,1>`, 30 us x 6283, ~12%): tried a SWAR `__vsubss4` in the shim (the shim's is a per-byte
  loop; the SWAR form is identical on 262M random pairs on the GPU) - no decode speedup (90.7 vs 91.9 tok/s) and, unexplained, the row logits
  changed slightly (not timing related: AMD_SERIALIZE_KERNEL=3 gives the old bits) - reverted.  So Q6K is not ALU bound; look at memory access
  (`load_int_b2` = two 16-bit loads, 4 warps a row, 8192 one-row blocks) instead.  `#pragma unroll 4` on the block loop: no change either
  (bit-identical, 89-92 tok/s noise) - reverted.  Q6K blocks are 210 B (2-byte aligned) so 16-byte vector loads need funnel-shifts from aligned words.

## MTP drafter

- [x] MTP drafting works on the 7900 XT: new pack `Qwen4-35B-A3B-IQ3_XXS-mtp.basalt` (reconverted from the UD-IQ3_XXS gguf with
  `convert.py --gguf ... --mtp-source /mnt/S980-A/export/mtp-qwen4-35b-a3b-bf16 --compat-bf16 --no-vision`, 62 s; the BF16 `mtp.*` tensors from
  `mtp_fetch.py fetch --repo Qwen/Qwen4-35B-A3B`).  `draft_attn_chunk` needed a one-buffer tile on AMD (two were 79 KiB of LDS).  Prompt p_a,
  `--drafter mtp`: --spec 2: 101 tok/s, --spec 3: 105 (best), --spec 4: 98, --spec 6: 96 (no MTP: 91.9); acceptance ~0.57 of drafts;
  drafting 1.5-2.7 ms/round (per-step graphs: HIP has no conditional graph nodes).  Not bitwise the same as drafting off (window shapes pick
  different kernels): mean |dlogit| 0.26 over 370 top-5 logits, one near-tie flip at token 79 (gap 0.02).
  Next: profile the draft path (emulated MMA in draft_attn_chunk, per-step graph launches), other prompts (code, structured output) for acceptance.
- [x] MTP acceptance gap vs CUDA (found 2026-12-16): the same pack on the NAS 5060 Ti (CUDA) accepted 0.80 (code) / 0.59 (prose) of drafts, the
  7900 XT 0.69 / 0.49.  Drafts made from the same context as a *prompt* were equal on both builds (first draft right 10/12 on each), but drafts
  made in decode after a `T >= 2` window (T=2 any `a`, T=3 with a=1) were weak (p0 mean 0.39-0.61 vs 0.9) - AMD only.  Cause:
  `native_q80_mma_kernel` (and the `_seg_`, IQ3_S and IQ4_XS MMA kernels) have bodies under `#if __CUDA_ARCH__ >= 800`, which hipcc never
  defines, so they compile to nothing, while `mmvq_mma_sms()` read the shim's cc 8.0 and sent any Q8_0 product of >= 7 columns there: the
  draft layer's `fc_hidden` / `fc_embedding` (4 columns a row, so any window of 2+ rows) left their outputs stale.  `mmvq_mma_sms()` now
  returns 0 under HIP (iq_kernels_launch.cuh, native_mmvq_iq4xs_mma.cuh).  Greedy code: acceptance 0.754 -> 0.826, 2.03 -> 2.50 tokens a
  round, 127 -> 147 tok/s.  LESSON: a kernel whose body is `__CUDA_ARCH__`-guarded compiles to an empty kernel here, with no trap; audit the
  other `__CUDA_ARCH__ >= 800/900` bodies (dense_tc_*, mx_mma, nvfp4_grouped_mma, expert_tma, moe_fused_*) for a launcher the shim's cc lets
  through.  `BASALT_DRAFT_TRACE=1` prints one `DT pos T a n tok:prob...` line a draft round (CUDA and AMD) - how this was found.

- [ ] later: build the pack's MTP section from Strata's `mtp-Qwen4-35B-A3B-Q4_0.gguf` (blk.40, 4-bit experts) instead of basalt's Q2_0-from-BF16 and
  compare draft acceptance and decode speed.  Needs an importer to the `mtp.*` BF16 directory + manifest `tools/convert/mtp_fetch.py` writes
  (dequantize Q4_0, map blk.40.* / nextn.* names and check the layout against the HF tensors); the experts would still be requantized to Q2_0
  unless the converter learns a Q4_0 expert blob (the engine's `mtp/experts` layout is Q2_0 only).  Basalt's way (BF16 -> Q2_0) goes first.

- [ ] `--max-context` costs decode speed even with `--kv-resident` (found 2026-12-16, MTP pack, `--spec 3`, sampled, 3 seeds): code on the NAS 5060 Ti
  135 tok/s with no context flags, ~125 at max-context 300000, ~108-113 at 400000 (kv-resident 20480 or 32768 makes no difference in that range);
  prose is unaffected.  `--max-context 400000` alone (no kv-resident) is worse: NAS 80 code, 7900 XT 110 code (-23%), 95 prose (-13%).  On the 7900 XT
  with kv-resident the cost is ~2% (140 vs 143), so it is the same effect but much smaller there (more VRAM left for experts).  Suspect something
  sized by max-context in VRAM (per-cell index / selection buffers) that takes room from the expert cache; find it and see if it can be trimmed
  or kept on the host.  The user runs `max-running 2`, so a high max-context is needed.  Measure with hip-port/bench_mtp.py-style runs plus
  `--max-context N` at 100k/200k/300k/400k, and check VRAM use and the expert-cache size the start-up prints.

## KV cache formats (later)

- [ ] look into other KV formats for AMD: Q8_0 (32-value groups, inline fp16 scale; basalt's INT8 KV is 64-value groups with separate scales and
  offset-binary bytes), Q4 / int4, and an AMD form of NVFP4 KV (the `FP4` template path of `verify_attn`, the union/split-D kernels and `kv_stream`
  are still emulated or trapped here).  Smaller KV matters at long context; check quality and the 64 KiB LDS limit for each.
- [ ] try to avoid the fp16 conversion of the INT8 KV: every attention kernel expands the codes to fp16 in LDS (`v_expand8`, union `expand()`) before the
  WMMA.  RDNA3 has an int8 WMMA (`wmma_i32_16x16x16_iu8`): QK^T could run on the codes directly (scale per 64-dim group applied to the partial sums,
  Q quantized to int8) and skip the expand pass and its LDS traffic; PV needs P quantized (or stay f16 for V).  Costs accuracy - compare logits.

## Correctness / hygiene

- [ ] bit-level compare against CUDA is not possible (different kernels); per-layer residual dumps would localize sub-noise bugs.
- [ ] fp16-KV attention needs > 64 KiB LDS: only `--kv int8` runs.
- [ ] review the ~150 asm trap sites.
