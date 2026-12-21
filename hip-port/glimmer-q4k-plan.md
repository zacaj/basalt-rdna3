# Muse Glimmer 1.5 on HIP via the Q4_K GGUF (plan)

Goal: run `Muse-Glimmer-1.5-30B-INT4-Q4_K-meta-models.gguf` (`/var/mnt/3TB-D/models/`) on the 7900 XT through basalt, text only.
Packs for Glimmer today are NVFP4-only (see `docs/model-file/museglimmer.md`); this adds a Q4_K weight route and ports the rest to HIP.

## What the GGUF is
`general.architecture = muse-glimmer`, 52 layers, n_embd 6656, ff 19968, 32 q heads / 2 kv heads, head dim 128, window 2048 with a per-layer pattern
(`sliding_window_pattern`), rope base 5e5 (rotary on window layers only, per the pack docs), `final_logit_softcapping` 20, `logit_scale` 0.196.
Tensors: 418 Q4_K (type 12: attn q/k/v/gate/output, ffn gate/up/down, token_embd, output head), 313 F32 (norms: attn_norm, ffn_norm,
post_attention_norm, post_ffw_norm, attn_q_norm, attn_k_norm, output_norm). No vision tower, no drafter. ~17 GB.

## Steps
1. **Reference.** Check whether `~/bin/llama.cpp` runs `muse-glimmer` (arch name present?). If so it is the parity reference (logits / greedy tokens). If not, the reference is the
   existing NVFP4 path's math described in `docs/precision/museglimmer.md`, and verification is weaker (sanity text + a PyTorch/numpy layer check from the GGUF).
2. **Converter.** `convert.py --gguf FILE --out X.basalt` for arch `muse-glimmer` (thin or fat pack): copy GGUF kv into `meta.gguf_kv` under the names `pack.cpp` reads, tokenizer from the GGUF,
   tensors kept as Q4_K / F32 (no padding of the 202,048 rows needed for Q4_K). Look at how the qwen35/qwen4 GGUF route does it and at `pack.cpp` to see which names/shapes it requires.
3. **Pack loader (`pack.cpp`, `pack.hpp`).** Accept Q4_K projection tensors (`attn_q/k/v/gate` as separate tensors, not the fused `attn_qgkv`), norms in F32 (NVFP4 pack: BF16 with `1 + w`; check whether the GGUF
   norms already include the +1), and a plain Q4_K embedding/head.
4. **Session weights.** New `Format::Q4K` path in `session_forward.cpp` / `session_prompt.cpp` / `prompt.cpp`: decode products via the existing native Q4_K mmvq kernels (`native_mmvq*.cu`),
   prompt products via the existing Q4_K MMQ prefill; attention, glue and norms unchanged. Keep NVFP4/STQ branches under `#if !HIP`.
5. **Port the shared GPU code to HIP.** `attn.cu`, `attn_mma.cu`, `attn_prompt.cu` (inline PTX mma/ldmatrix/cp.async via `ptx_compat.cuh` or WMMA fp16/bf16), `glue.cu` (`__float2bfloat16_rn`),
   `kv_fp4.cuh` (only for `--kv nvfp4`: stub), cuBLAS pointer-mode calls in `prompt.cpp`/`split_blas.cpp` (hipblas names / shim). STQ and mxfp8 kernels get marker stubs on HIP.
   Vision and drafter targets stay out of the HIP build (or stubbed) since the pack has neither.
6. **Build/CMake.** `museglimmer.cmake`: on HIP skip `museglimmer_stq_mxfp8` and the vision/split pieces that don't compile; add `museglimmer` to the opt-in `MODELS` list.
7. **Tests.** adapter/pack CPU tests on the new pack; `museglimmer_forward_test` (greedy tokens) against the reference from step 1; short chat via `basalt serve`; A/B speed (decode tok/s, prompt tok/s, VRAM at 4K / 32K ctx).
8. **Docs.** `hip-port/TODO.md`, `docs/model-file/museglimmer.md` (Q4_K pack section), this plan's results.

## Risks / open questions
- 17 GB of Q4_K weights + 1.4 GB embedding/head already counted + KV on a 20 GB card: expect a small context; the int8 KV default helps. Check headroom early.
- Sandwich norms, gated attention, q/k norms and the softcap/logit scale conventions must match the GGUF's (e.g. whether norm weights already hold `1 + w`).
- If llama.cpp lacks `muse-glimmer`, the correctness bar is weaker; ask before relying on a hand-written reference.
- Q4_K here is "INT4 QAT stored losslessly": dequant must be exact, which the existing Q4_K kernels already are.

## Progress
- Step 1 done: `~/bin/llama.cpp` (branch zac-stock) has `muse-glimmer` (`src/models/muse-glimmer.cpp`). Its old `build-rocm` binaries segfaulted (mixed library versions); `./build.sh rocm` fixed it.
  Reference run: `build-rocm/bin/llama-completion -m GGUF -ngl 99 -no-cnv --jinja --temp 0 -p ...` (the default template path aborts), ~36 tok/s decode, sensible output.
  Graph conventions to match: GGUF norm weights have +1 folded in (basalt's NVFP4 pack stores w and applies 1 + w); q-norm weights absorb the QK scale (k-norm is ones);
  an unweighted RMS norm follows the embedding; post-attn / post-FFN norms use eps 1e-8; gate = sigmoid(attn_gate @ pre-attn x) multiplies the attention output before `attn_output`;
  `logit_scale` 0.196 and softcap 20 on the logits.
- Step 2 mostly done: `convert.py --gguf GGUF --no-vision --out ~/models/Muse-Glimmer-1.5-30B-Q4K.basalt` already works (14.6 GiB, 12.9 s; Q4_K stays in the `gguf` section).
  But its meta arch is `muse-glimmer` with `muse-glimmer.*` kv keys; `pack.cpp` wants arch `museglimmer`, `museglimmer.*` keys and extra keys
  (`attention.post_norm_epsilon`, `attention.q_scale`, `output_multiplier`) that the NVFP4 converter synthesizes. Next: decide the arch/key mapping (a Q4_K mode flag in meta) and write those keys.
- Revised design (after reading the session code): NOT a separate lean session. The existing session already has a second weight route (STQ) beside NVFP4 at ~6 call sites in `session_forward.cpp` / `prompt.cpp` / `split_forward.cpp`, so Q4_K is a third branch there. The ModelSession contract (KV pools, slots, batch windows) is large, so a new session would repeat it.
- Step 5 (compile port) done, `MODELS="...;museglimmer"` builds on HIP: ptx_compat bodies in `attn_mma.cu`, `attn.cu` (prefetch), `stq_pair_common.cuh`, `vision/kernels.cu`; cublas/cublasLt pointer-mode shim names; `__CUDACC__` guards in `kernels.hpp` widened to `__HIPCC__`; `attn_prompt.cu` (TMA producer ring) is a throwing stub on HIP;
  the STQ kernels and the mxf8f6f4 prompt kernel are not built on HIP (`stq_hip_stubs.cpp` refuses STQ packs). The decode-side tests need a pack and fail without one.
- Remaining: (a) prompt attention on HIP through the decode attention kernels (`attn_mma`), (b) the Q4_K branch: pack loader (arch/key mapping + Q4_K mode flag), weights, decode and prompt products via native mmvq / MMQ, q8_1 activation quantize, norm conventions, (c) parity vs llama.cpp, (d) speed/VRAM, concurrent slots.
- Q4_K route works (Dec 20): `basalt serve Muse-Glimmer-1.5-30B-Q4K.basalt` answers "The capital of France is" with " Paris. The capital of France is Paris..." like llama.cpp and writes a coherent 200-token story.
  Fixes it needed: the GGUF's q/k rows are in llama.cpp's adjacent-pair rope layout (permuted back to the checkpoint's order as q4_mat reads them), the wide K-quant MMA kernels trap on HIP (off), the GGUF's norms are F32 `1 + w`.
  Numbers (7900 XT, int8 KV, 8K ctx): decode 32.6 tok/s single stream (llama.cpp 36), prompt 97 tok/s (decode windows); 4 requests at once 18 tok/s each, 72 tok/s together (2.8x a single stream; wall 11.3 s for 800 tokens vs 7.9 s for 200).

## Logits check (Dec 20)
`hip-port/glimmer_q4k_logits.py` (llama-server one prefix a request vs the engine's `score=` teacher-forced mode, top-64 each, run under the GPU lock):
156 positions over a prose and a code text: top-1 agrees at 155 of 156; mean KLD 5.4e-4 (prose, 93 tokens, worst 0.0058) and 5e-5 (code, 63 tokens, worst 0.0008).
That is the q8_1 activation rounding's size. (The script's nll columns are not comparable; its KLD and top-1 are.)

## Drafting (Meta's DFlash 2 drafter) - findings
- A drafter GGUF exists: `/var/mnt/3TB-D/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K-meta-models.gguf` (1.9 GB, arch `dflash`, 5 layers, block 16, conv kernel 2 / group 16, selector rank 256 / top-k 16, window 2048, target layers [2,14,26,38,50] = taps after layers 1,13,25,37,49 as basalt's kTapLayers, 8 kv heads).
  Tensors: Q4_K attn q/k/v/o and MLP gate/up/down per layer, one stacked Q4_K `fc.weight` [33280][6656] (5 taps x 6656 rows), BF16 conv projections (`attn_conv_proj`, `ffn_conv_proj` [6656][1664]), F32 conv bases, norms, selector (BF16 hidden [6656][256], predecessor/successor [256][202048]).
- The drafter's passes are shared and already run on HIP for Qwen 4 (`spec/dflash2_block.hpp`: the model supplies an `Ops` struct for its products). Glimmer's `DraftOps` is NVFP4 window-gemm; the Q4_K drafter needs `DraftOps` over `native_mmvq` (type 12) and BF16 products.
- Expected gain (RTX 5090, NVFP4 pack, docs/models/museglimmer.md): 91 -> 292 tok/s conversation, 89 -> 999 structured, 90 -> 199 prose. Decode here is weight-bandwidth bound like there, so the drafter should pay off; the drafter pass reads ~1.9 GB against the target's 14.6 GB.
- Work: (1) converter: add the drafter GGUF as `dflash.*` tensors + `museglimmer.dflash.*` keys (`convert.py --drafter GGUF` for this arch); (2) loader `DraftWeights` with Q4 matrices (fc split by tap, q/k rope-order permutation check against llama.cpp's dflash graph); (3) `DraftOps` on Q4_K + BF16 products; (4) `body_q4k` taps (`drafter_tap` after layers 1/13/25/37/49, the anchor/mask embedding rows without the norm) and the prompt windows' `draft_commit`; (5) parity: greedy output with and without the drafter identical; speed A/B.

## Drafter (DFlash 2) results

- `adapter.cpp draft_block()` now reads `dflash.block_size` from the `dspark/gguf` section (Q4_K packs have no `museglimmer.dflash.*` kv).
- Greedy output with `--spec 15` identical to `--spec 0` on both test prompts; with `--spec 3` the prose prompt flips a near-tie at token 2 (batched verify rounds differently), code identical.
- Quality matches llama.cpp (`--spec-type draft-dflash2`, depth 3): accepted per round conv 1.24 (llama) vs ~1.1 (basalt), code 1.9 vs 2.3.
- Speed is the gap: basalt 17.9/29.5 tok/s (spec 15), 29.7/36.2 (spec 3) vs 32.4 plain; llama.cpp 46/61. A basalt window costs ~2.3x a plain step (drafter 5 layers + 2x BF16 256x202048 selector tables + verify). Next: profile the window (selector reads ~200 MB, mmvq BF16 path, head), default depth 3.

### Drafter window profile (rocprofv3 kernel trace, `--spec 3`, code prompt, decode phase only)

GPU busy ~60 ms per draft+verify round (plain step ~31 ms). Share of decode GPU time:
- 55%: `native_mmvq_multi_kernel<Q4KTraits,3,4,1>` (target verify, 4 cols) 86 us/call vs 54 us for the 1-col kernel (1.6x for 4 cols; ideal ~1.1x)
- 24%: `native_mmvq_multi_kernel<Q4KTraits,8,4,1>` (drafter, block 16 = 2 tiles of 8 cols, each tile re-reads the weights) 252 us/call, ~15 ms/round
- 4%: attention mma, 3%: 1-col mmvq (head), rest small (rms/add_norm/ffn_end ~5%); BF16 selector (`mx_mmvq` type 30) only ~1.5%.
Levers: speed up the multi-col Q4_K kernel (verify), run the drafter's 16 columns in one weight pass.

### Q4_K wmma kernel (RDNA3, 5+ columns) - `native_q4k_wmma_kernel` in `native_mmvq_wide_kquant.cu`
- 16 weight rows x 16 columns a CTA, 4 waves split the K blocks, `wmma_i32_16x16x16_iu8` with the activations as the builtin's A operand (so the accumulator is transposed and every row scale is lane-local); one 16-byte qs load feeds two sub-blocks. Min term from Q8_1 `ds.y` (upstream's way): ~1e-3 of the column max off the one-column kernel (not bitwise; `q4k_wmma_test`). `BASALT_Q4K_WMMA=0` turns it off.
- Streaming from VRAM (`q4k_wmma_test`, weights rotated over 600 MB): 6656x19968 at 16 columns 924 -> 318 us, 8 columns 461 -> 234 us, 5 columns 309 -> 216 us; 2-4 columns no gain (~195 us, 2x the memory floor; latency-bound), so it only takes ncols >= 5.
- End to end (dflash pack, `--spec N`, int8 KV, 250 tokens, temperature 0): plain 32.3 tok/s; spec 8: 44.5 (prose) / 65.2 (code); spec 16: 39.9 / 69.5; spec 3: 37.2 / 42.0. llama.cpp with the same drafter: 46 / 61. Prompt read 97 -> ~205 tok/s (16-column windows). Logit check unchanged (KLD 5.4e-4 / 5e-5, top-1 155/156). Greedy outputs differ from the pre-wmma ones at a near-tie (rounding), spec on/off differ the same way.
- Caveat for A/B runs: a stale server on :3021 (a rocprofv3 wrapper kept the socket) answered runs for ~40 minutes of this session; check `ss -ltnp | grep 3021` and the log for "port in use".
- Open: 2-4 column verify (55% of a spec-3 round) still ~2x its memory floor; default `--spec` (16) vs 8 for this pack (prose prefers 8, code 16).
- Tuning (bench streams 75 MB of weights; 1-column kernel = 121 us = ~620 GB/s, the practical floor): more row tiles per wave (RT 2/4) was slower (not activation-traffic bound); loading each lane's whole 144-byte row block in one burst and prefetching the next block (`Q4kRowBlock`) took 5-8 columns 234 -> ~200 us and 16 columns 318 -> 265 us. End to end (real server): `--spec 12` 51.4 / 82.5 tok/s (prose / code), `--spec 8` 50.8 / 74.1, `--spec 16` 47.0 / 81.6; prompt ~240 tok/s. Left: ~100 vmem instructions per 16-row block from the activation fragments and per-column Q8_1 scales (stage them in LDS), and 2-4 columns (verify at small `--spec`) still on the dp4a kernel.
- Prefill/epilogue pass: the per-column Q8_1 scale loads (8 scattered global loads per sub-block) were ~35% of the kernel (variants: no ds loads 263 -> 170 us at 16 columns, no epilogue at all 165). Each lane now loads its own fragment column's `ds` once per sub-block and the 8 accumulator columns get theirs through `__shfl`: 16 columns 263 -> 186 us, 8 columns 205 -> 172 us, 3-4 columns ~165 us (old dp4a kernel 211-244), so the threshold is now 3 columns. End to end: `--spec 16` 66.4 / 108.6 tok/s (prose / code), `--spec 8` 58.2 / 84.8; prompt 2438 tokens 229 -> 295 tok/s (short prompts ~315). The wmma kernel is still 16 columns' worth of ~150 us per 75 MB matrix (T64 621 us: ~27 TOPS, per-column-tile work, not weight bandwidth). Next for prefill: activation fragment loads / larger row tiles with the new epilogue, a bigger window than kRows=16 only pays once the per-tile cost is lower, attention (16% at 2.4K context).
- Prefill experiments (kept out): NT column tiles per CTA sharing one unpacked weight block (NT=2/4) spill (256 VGPRs, 372 B - 2 KB scratch) and at 64 columns are no faster than NT=1 (639 vs 610 us on 6656x19968), forcing waves_per_eu or `#pragma unroll 1` on the sub-block-pair loop makes it 1.3-3x slower (dynamic register indexing / spills); the one-block-ahead prefetch buffer measured no faster than the whole-block burst load alone, so it was dropped (36 VGPRs). Prefill on a 7758-token prompt: 249 tok/s (2438 tokens: 298; attention grows with context).
- Why ~300 tok/s is near this kernel's ceiling: 60 GFLOP per token and ~28 TOPS achieved at 32-64 columns (100-123 TOPS peak) is ~470 tok/s for the products alone. The kernel feeds each wmma straight from global/L1 (2 x 16 B a lane, both lane halves duplicated), so it is L1-bound; more would need LDS-staged tiles with register blocking (a real GEMM: 64x64 CTA tiles, activation tile in LDS shared by the waves), not a tweak.

### Prompt GEMM (`native_q4k_mmq_kernel`) and 64-row prompt windows
- llama.cpp on the same GPU and prompts: 886 tok/s (2438 tokens) / 889 (7758), flat with context; basalt before this: 298 / 249 (16-row windows: the whole 14.6 GB of weights read 153 times for 2438 tokens, ~28 TOPS from a kernel fed straight from L1).
- New: 64x64 CTA tile, 4 waves of 32x32 (2x2 wmma tiles), per 256-wide K step the weights and activations staged raw into LDS (activation column stride 73 dwords for conflict-free fragment reads), two barriers a step (double-buffering through registers spilled and was no faster). Compute alone 46 TOPS; with staging 1.67 ms for 256 columns of 6656x19968 (41 TOPS) vs 2.3 ms for the L1-fed kernel; used from 64 columns when n_out % 64 == 0 and weights/activations are 16-byte aligned (`BASALT_Q4K_MMQ_MIN` overrides the 64).
- A Q4_K session's windows are now kBatchRows (64) rows wide (`MuseGlimmerModel::window_rows`, `lay_shared` estimates), and prompt pieces run as windows of up to 64 rows; decode windows (`--spec` <= 16) are unchanged.
- Accuracy bug found on the way: the wmma kernels took the min term from Q8_1's `ds.y` (d*sum, fp16): fine on random data (1e-3 of column max) but KLD vs llama.cpp went 5.4e-4 -> 3.9e-3 on real text once the 3-4 column route used it (the earlier KLD check never exercised that route). Both kernels now take the exact int8 byte sum (dp4a against ones) packed with d8 in one word (one shuffle / one LDS read per element): kernel error vs the one-column kernel 1e-3 -> 3e-7, KLD back to 5.8e-4 / 6e-5 (top-1 92/93, 62/63), cost 12-16% of kernel time.
- End to end (dflash pack, int8 KV): prompt 2438 tokens 298 -> 376 tok/s, 7758 tokens 249 -> 304; decode `--spec 16` 55.5 / 93.0 tok/s (prose / code), `--spec 12` 53.0 / 86.9, `--spec 8` 52.0 / 75.2 (plain 32.3).
- Next for prefill: a still-wider window than 64 (drafter ring/`cpos_h` and the head's logits are sized for 64), attention (16% at 2.4K context, grows with context while llama.cpp stays flat), fewer barriers / registers in the GEMM (VGPRs 211 + 96 B scratch).

### Prompt attention and 128-row windows
- The decode attention splits a row's keys into up to 64 chunks of >= 16 (32 for a 2048-key window): 64 blocks of two tiles each, mostly setup. For a prompt window (> kRows rows) `Attn::chunk_min` = 128 (`attn_split.cuh` takes `min_chunk`, the merge reads the same value): 16 -> 128 keys +5% prefill at 7.7K, 256 -> 297 tok/s and 512 -> 239 (too few blocks to fill the SMs). `Attn::lo_q` = false for those windows: the scores take the queries as one fp16 term (llama.cpp's f16 attention does the same), half the score products, +7%; same greedy answer, same KLD.
- A Q4_K pack's windows are `kQ4Rows` (128) rows: `window_rows`, `lay_shared` estimates, the staging stride and `cpos_h`; the head's scratch is sized for a decode window's rows (`hraw` min(R, kRows)).
- Prompt read, dflash pack: 2438 tokens 376 -> 454 tok/s, 7758 tokens 304 -> 433 (llama.cpp 886 / 889). Decode unchanged (`--spec 16` 55.5 / 91.4). A 7.7K-token context still answers "what does Sentence 250 say" correctly.
- (Superseded below: the native flash kernel.) Remaining: the prompt GEMM (VGPRs 211, ~41 TOPS vs ~60+ implied by llama.cpp) and attention, which still runs on ptx_compat's emulated m16n8k16 (shuffle gathers; a native-WMMA flash kernel with keys as the M dimension is the real fix).

### Native-WMMA flash attention for prompt windows (`attn_flash_kernel`, attn_mma.cu, HIP only)
- Keys on the WMMA's M dimension: S^T[key][head] = K . Q^T (`wmma_f32_16x16x16_f16`, A = a 16-key tile of K rows from LDS, B = the warp's queries as fp16), so lane l holds head l % 16 and keys 2i + l / 16: the softmax statistics are lane-local (one xor-16 exchange); the probabilities (fp16, slots even keys then odd on both lane halves) are the B operand of O^T[d][head] = V^T . P^T (V staged transposed in LDS). A block = 4 consecutive positions (a warp each) of one kv head over one key chunk, 32-key stages dequantized (F16 / I8) into LDS; results go into the decode attention's chunk scratch, so `attn_merge_kernel` (merge, sigmoid gate, bf16) is unchanged. Used for windows > 16 rows (`Attn::flash`, chunk_min 128), one segment, no tree, F16 or I8 caches; others keep the decode kernels. `BASALT_NO_FLASH=1` turns it off.
- Prefill (dflash pack): 2438 tokens 454 -> 559 tok/s, 7758 tokens 433 -> 557 (flat with context, as llama.cpp's 886 / 889). Checks: int8 KV, 6993 tokens of source code, 160 greedy tokens identical to the old kernel; Sentence-250 retrieval over 7.7K tokens identical; fp16 KV: reasoning text identical, the answer after it differs at a near-tie. Decode untouched (`--spec 16` 57.3 / 87.7).
- Not checked: unit test of the kernel against attn_decode on random caches (the model-level checks above are what exists), `--kv fp8`/`nvfp4` (fall back), batched windows (segments > 1 fall back).
