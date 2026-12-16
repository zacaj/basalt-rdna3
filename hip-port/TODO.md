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

- [ ] ~50-54 tok/s vs Strata's ~94 (no spec).  Profile (128 tokens, spec 2, prompt p_a, 2359 ms GPU, 126k launches): `native_down_multi_kernel<23,true,0>`
  (IQ4_XS MoE down) 27% at 710 us/call (its gu twin is 181 us - 4x for the same layers: look here first); Q6K mmvq multi 8.5%;
  native_small_q80 7.5% (15k launches x 11.5 us); native_gu<23> 6.9%; verify_attn 5.2% (110 us); hc8_down + hc8_up 9% (8.3k launches
  each, ~13 us); native_gu/down<18/21> 7.3%; bf16 mmvf pair/multi 5%.  Many small launches: launch overhead / graph capture also worth a look.
- [ ] other kernels still on the emulated m16n8 MMA helpers (`hip_wmma.cuh` mma_m16n8k*): QSA decode attention, gqa_mma, etc.
- [ ] MTP draft chain is off (`cond_off_`, conditional graph nodes unavailable on HIP).
- [ ] trapped Blackwell kernels not yet reached: `gdn_gating_proj` (cluster), `gqa_mma` f16-accumulate MMA, qsa_prompt_union named barriers.

## Correctness / hygiene

- [ ] bit-level compare against CUDA is not possible (different kernels); per-layer residual dumps would localize sub-noise bugs.
- [ ] fp16-KV attention needs > 64 KiB LDS: only `--kv int8` runs.
- [ ] review the ~150 asm trap sites.
