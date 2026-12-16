# HIP / RDNA3 port - todo

Profile basis: 2048-token prefill of Qwen4-35B-A3B-IQ3_XXS, `--spec 2 --prefill 512 --kv int8`, `rocprofv3 --kernel-trace --stats`
(1145 ms GPU, 1546 tok/s after the WMMA ports).  Rule of thumb agreed: do everything worth 5%+ of prefill, then decode.

## Prefill

- [ ] `union_attn_kernel` (qsa_prompt_union_tile.cuh) - 130 ms, ~11%.  A warp per query, 8 heads as the 8 MMA columns, ~128 emulated
  m16n8k16 MMAs per 64-key stage; the score / softmax / P-repack / PV register layouts are all NVIDIA m16n8, so swapping the MMA call
  is not enough.  Plan: QK^T with A = Q (heads padded to 16 rows), B = K rows direct from LDS; P handed to PV through a small per-warp
  LDS buffer (8 heads x 64 keys f16); V stored transposed in LDS by `expand()` so PV's B operand reads contiguous keys.  Q fragments
  need ~128 VGPRs (16 k x 8) - watch for spills (or re-read Q from LDS and shrink the stage).  Will not be bit-identical (the
  softmax-sum order changes); compare to CUDA with the same noise-floor method as the other ports.  LDS budget is 64 KiB.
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

- [ ] ~50 tok/s vs Strata's ~94 (no spec); profile first.
- [ ] other kernels still on the emulated m16n8 MMA helpers (`hip_wmma.cuh` mma_m16n8k*): QSA decode attention, gqa_mma, etc.
- [ ] MTP draft chain is off (`cond_off_`, conditional graph nodes unavailable on HIP).
- [ ] trapped Blackwell kernels not yet reached: `gdn_gating_proj` (cluster), `gqa_mma` f16-accumulate MMA, qsa_prompt_union named barriers.

## Correctness / hygiene

- [ ] bit-level compare against CUDA is not possible (different kernels); per-layer residual dumps would localize sub-noise bugs.
- [ ] fp16-KV attention needs > 64 KiB LDS: only `--kv int8` runs.
- [ ] review the ~150 asm trap sites.
