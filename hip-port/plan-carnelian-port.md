# Porting from Carnelian v2026.12.15 (triage 2026-12-28)

Source: github.com/android-imdad/Carnelian, commits `d9aee3267` (Glimmer), `bec051814` (gfx11 batched), `7228caa29` (Glimmer
prefill).  Their numbers are from a 7900 XTX and were not reproduced here.  Judge each item by whether the technique fits
basalt, for any quant or model (user, 2026-12-28), and count concurrent throughput.

## 1. Prompt products on the 16-bit GEMM with a large conversion slice

- [x] Glimmer prompt windows (`session_q4k.cpp`), all GGUF quants.
- [x] NemoChonk (`Prompt::kDenseScratch`) and the dense engine (`kW16Bytes`): 64 MiB slices too (+1% and +10% served).
- [ ] Glimmer windows past 1024 rows (the ring holds `kChunk` rows): the GEMM gains more at 2048, VRAM is the limit.
- [ ] Unexplained gap: they claim Glimmer Q4_K_XL prompt reads of 1,563-1,576 tok/s (4k / 16k, 7900 XTX) against ~890
      here (32k, 7900 XT).  The bigger card does not cover 1.75x.
  Compared 2026-12-30 (`7228caa29`; trace of a 31.8k read, 863 tok/s unprofiled): of 37.6 s the 16-bit multiply is 24 s
  (~66 TFLOPS), attention 7.7 s, weight conversion 1.75 s, idle 5.2 s.  Ours is `gemm16_amd_kernel` (`src/prefill/
  gemm16.cu`), 128x128 tiles, K step 64: the same tile as their `dense_128x128_bk64`; they also have `128x256_bk32`, and
  claim ~99 TFLOPS (XTX; ~87 scaled by CUs).  Standalone on Glimmer's weight slices (temporary bench, per layer):
  48 / 57 / 58 / 63 / 64 TFLOPS at 256 / 512 / 1024 / 2048 / 4096 rows, so longer windows are worth only +9% / +12% on
  the multiply (~6-8% of a read).
  **Their kernels here** (2026-12-30, same harness, outputs match ours to 1e-4): per layer at 1024 rows ours 61.0, theirs
  128x128 60.7, 128x256 55.0; at 4096 rows 64.4 / 70.9 / 66.0 (best single shape 71).  Their ~99 TFLOPS does not
  reproduce on the XT, so **not ported**: nothing at our window, ~10% on the multiply at 4096.  Why their end-to-end
  figure is higher (1576 tok/s is ~79 TFLOPS for the whole read) is not explained; no XTX here.
  `~/tmp/llama-ab/basalt-unattended-1228/carn/`.

## 2. Decode windows and batching (profile basalt first)

Basalt's scaling, measured 2026-12-28 (`bench.py run code -j N`, `max-context 16384`, all slots' tok/s):

| slots | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Qwen4-35B IQ3_XXS, drafted | 173 | 230 | 246 | 307 |
| Qwen4-35B IQ3_XXS, `spec 0` | 101 | 160 | 247 | 290 |
| Glimmer Q4_K, drafted | 87 | 105 | 162 | 144 |
| Glimmer Q4_K, `spec 0` | 32 | 42 | 79 | 150 |

Drafting adds nothing to Qwen4 from 4 slots.  Carnelian claims 646 tok/s at 10 slots, undrafted, on a 7900 XTX (another
quant and prompt, so not like for like): about twice ours, more than the card explains.  **Start with Qwen4 batched
decode**: profile it at 8 slots.  Glimmer drafted loads at 2 and 4 slots since the batch
buffers were cut to the batch window (DONE.md); the KV pool limits it from 5 (TODO.md).

| item | theirs | basalt today | applies to |
|---|---|---|---|
| gate + up + SwiGLU + Q8_1 in one kernel | `ffn_swiglu_q8` | 3 launches | every quant |
| residual add + RMSNorm + Q8_1 in one kernel, no f32 copy | deferred `residual_rmsnorm_q8_1` | add_norm, norm, quantize | every model with this chain |
| q, k, v, gate products on separate streams | 3 aux streams | in order | decode windows |
| wide-batch matvec: K split across waves, half the weight loads | `rdna_mmvq.cu` | own wide kernels | Q4_K .. Q8_0, IQ4_XS, 4-16 columns |
| grouped attention / GDN conv for 9-16 rows | `STRATA_GFX11_BATCH_WIDE` | check which kernels run at those rows | Qwen4 |
| paged batched attention, double-buffered | `gqa16_paged_batched_decode_hs` | upstream's | Glimmer batched |

## 3. Small or pack-specific

- [ ] [deferred] GPU repack of attn_k / attn_v for IQ quants at load: needs an IQ Glimmer pack in use (IQ3_XXS exists).
- [ ] [deferred] Coalesced embedding gather: under 1% by size.
- Already in TODO from v2026.12.14: tree drafting, NemoChonk batching.
