# HIP / RDNA3 port - todo

Tags: [bug] crash or wrong result, [warn] warning/log problem, [perf] speed, [feat] not implemented, [deferred] parked on purpose,
[correctness] verification/hygiene, [note] context only (not work).  Model tags: [qwen4] [swift] (FN) [glimmer] [mistral5] [dsv4] [exl3] [mxfp8].
Area tags: [serve] [cli] [mtp] [dflash2] [prefill] [decode] [kv] [fmt] [trap] [nas].  Items are in priority order, top to bottom.

## Todos (higher priority first)

- [ ] [perf][mtp][qwen4] the MTP draft head is an exact pass over the whole vocabulary per draft step: on Gyro-M
  (Q8_0 head) `q80p_rows_kernel<64,1>` is 514 ms of a 4.1 s decode (12%, ~0.9 ms a step, 2026-12-24 profile).  A proxy or
  screened draft head would cut most of it (the q80 screen exists for the DFlash 2 drafter).
- [ ] [correctness][mtp][dflash2][swift] greedy replies depend on the drafter (2026-12-24): one prompt, temp 0, the Swift pack's
  own MTP vs its own DFlash2 differ from character 328; its DFlash2 vs the GGUF DFlash2 from 661.  Qwen4-35B-A3B IQ3_XXS
  gave identical replies with MTP, borrowed MTP and DFlash2.  docs/models say greedy output is bitwise the same with
  drafting on or off: on HIP a window's width or composition seems to reach the values (EXL3 MTP vs no-spec diverged too).
  2026-12-24: the EXL3/STQ rows kernels are width-independent (`exl3_rows_parity`), and MTP vs no-spec still differs
  (EXL3 on 3 of 4 short prompts, STQ on 2 of 4): the dependence is elsewhere.
  2026-12-24: one such place found: the INT8 `verify_attn` two-row packets (the native WMMA path, any window of 2+ rows) are
  not bitwise the rows alone: `build-hip/qsa_verify_attn_parity 0` fails 4 of its 10 INT8 cases with "MISMATCH vs one-row
  calls" (NVFP4, a row a block on the same kernel, passes all 10; ctest has the test disabled on AMD, which hid it).
- [ ] [hygiene] NEEDS USER: add `-Werror=return-type` to the HIP build (a CMake change).  Two `bool` functions without
  a `return` shipped as undefined behaviour and crashed every teardown (see DONE, "serve shutdown SIGSEGV"); clang only
  warns.  All 609 engine sources are clean of it on 2026-12-24.
- [ ] [correctness][kv][serve][qwen27] a turn read from a restored conversation is not bit-identical to the same turn continued in
  its slot (2026-12-24, max-running 1 or 2; `prompt-cache 0` is deterministic): first-token logprob -0.027550 in the slot, -0.027695
  after evicting with a 24-token request, -0.027550 again after evicting with a 953-token one; -0.025725 in slot 2.  Text stays
  coherent.  Stale cells or a restore that leaves something behind; scripts `~/tmp/llama-ab/basalt-item19/two_turn_evict*.py`.
- [ ] [dense][feat][qwen27] NEEDS USER: add `qwen35` to `build.sh`'s default MODELS?  Without it `llm basalt` cannot run the 27B
  (README has the separate build).  No drafter yet: `arch/qwen35.py` drops the GGUF's MTP block and packs no DFlash2 (the engine's
  window kernels now take 32 rows).
- [ ] [dense][perf][qwen27] qwen35 dense speed, what is left after 2026-12-24 (see DONE: ~30 tok/s decode, ~660 pe):
  * prefill is now ~70% MMQ (`mul_mat_q<type,96>`, IQ4_XS 16.5 s of a 43 s profiled 26k prompt): the general MMQ tuning
    item below (`mul_mat_q`) applies.
  * decode attention after a long prompt: `decode_wmma_kernel` is ~570 us a call at 26k cells (16 a token, ~9 ms),
    latency bound (~15 us a 32-cell chunk).  Prefetching the next chunk into registers made it slower (837 us); unexplored:
    more splits/less LDS a block for more blocks in flight.
  * the drafters' attention (`gqa_window_attn`, wide launches) still runs the emulated `decode_mma_kernel`: a gfx11 form
    needs measuring on a DFlash2 run (qwen4exp).
- [ ] [dense][feat][inkling2] NEEDS USER: add `inkling2` (with `qwen35`, below) to `build.sh`'s default MODELS?  Onboarded
  and served (see DONE), but only a build with `MODELS="qwen4exp;deepseek41;mistral5;museglimmer;inkling2"` can run it;
  with the default build `llm basalt inkling2-mini` fails.
- [ ] [dense][perf][inkling2] next steps (2026-12-24; numbers in DONE):
  * not profiled yet, neither decode (`code`) nor prefill (`code-25k`: 800 tok/s).  Recipe in CLAUDE.md "Profiling a served
    model"; scripts `~/tmp/llama-ab/basalt-item22/{rocprof-basalt.sh,profrun.sh,req-code.py}` (written, not run).
    Candidates: attention is emulated MMA (`attn_split`, int8 caches; the fused cluster kernel is off on HIP, a native
    gfx11 WMMA form like `gqa_prompt_wmma.cuh` / `decode_wmma_kernel` may apply), the prompt path's TF32 MMA is emulated
    on fp32 shuffles (`prompt_ops.cu`), the drafter's Q8_0 window products.
  * `code-25k` prompt counts differ: basalt served 30827 tokens, llama-server refused the same request as 38131 (> 32768).
    Chat template or tokenizer: compare the two token id lists (raw `/v1/completions` greedy text already matches).
  * the pack's DSpark drafter came from a Q8_0 GGUF rounded to BF16; the checkpoint's `mtp.safetensors` may accept more.
    DFlash2 (`convert.py --dflash2`, incoai/Inkling-2-Mini-DFlash2) is untried on AMD: `inkling2_dflash2_parity` stops on
    "fp4 dense: smem: invalid argument".
  * not covered on HIP: nvfp4 / fp8 KV caches, vision (mmproj), two slots, the NVFP4 pack the NAS runs, `experts.cu`'s
    tile kernels (fault; only all-NVFP4 / all-MXFP8 packs would use them).
- [ ] [perf][kv][qwen4][nas] `--max-context` costs decode speed even with `--kv-resident` (found 2026-12-16, MTP pack, `--spec 3`, sampled, 3 seeds): code on the NAS 5060 Ti
  135 tok/s with no context flags, ~125 at max-context 300000, ~108-113 at 400000 (kv-resident 20480 or 32768 makes no difference in that range);
  prose is unaffected.  `--max-context 400000` alone (no kv-resident) is worse: NAS 80 code, 7900 XT 110 code (-23%), 95 prose (-13%).  On the 7900 XT
  with kv-resident the cost is ~2% (140 vs 143), so it is the same effect but much smaller there (more VRAM left for experts).  Suspect something
  sized by max-context in VRAM (per-cell index / selection buffers) that takes room from the expert cache; find it and see if it can be trimmed
  or kept on the host.  The user runs `max-running 2`, so a high max-context is needed.  Measure with hip-port/bench_mtp.py-style runs plus
  `--max-context N` at 100k/200k/300k/400k, and check VRAM use and the expert-cache size the start-up prints.
  RE-MEASURED 2026-12-23 (NAS 5060 Ti, cc49baa70, served, IQ4_XS MTP pack (no IQ3_XXS one there), `spec 3`, `max-running 2`, kv-resident 32768,
  sampled, 3 seeds): the big drop did NOT reproduce.  Short prompts, code/prose tok/s: default ctx 181.6/126.1, 100k 177.8/125.5, 200k 174.5/129.6,
  300k 173.2/127.2, 400k 174.4/125.4.  A 15.8k-token source-file prompt: 100k 130.2/134.1, 400k 130.2/130.7.  Warm expert-cache hit ~99% throughout;
  first cold 15.8k request 114.5 (100k) vs 107.1 (400k), one sample each.  Different pack, prompts and build from the Dec 16 run; which explains
  the gap is not known.  400k without kv-resident not re-run.
  The VRAM cost is real: expert slots 7238 (default) / 6501 / 6333 / 6164 / 5999 (400k), ~168 slots (0.27 GiB) per 100k with 2 slots.  Cause: the
  indexer's pooled keys (fp32 x 128 per 4 cells per QSA layer = 1.28 KB a cell per session, `qsa_state_bytes`), allocated whole in VRAM for
  max-context; kv-resident streams K/V only.  Possible fix: back them only as a conversation grows (as the elastic KV does) and lend the rest to
  the expert cache.  Not worth it for speed on these numbers; revisit if real sessions slow down or longer contexts are needed.
- [ ] [perf][decode][qwen4] other Strata deltas (ms/token): bf16 matvec +0.67 (basalt bf16_f32_mmvf_pair 16-24 us vs Strata's 4 us class), hc8 +0.5, Q8_0 dense +0.4 (packed layout), GDN +0.3.
- [ ] [perf][decode][qwen4] next: fuse the 111 quantize_q8_1 launches into their producers, fewer/larger small_q80 launches, look at what Strata's decode launches per token
  (profile its engine under rocprofv3) for the kernel count to aim for.
- [ ] [perf][prefill][glimmer] **TODO: fp16 prompt GEMM.** The prompt GEMM (`native_q4k_mmq_kernel`) is 89% of prefill at ~34 TOPS; its per-sub-block scale/min epilogue is about a third of its time (53 TOPS with it stubbed out). Idea: dequantize the Q4_K weights to fp16 in the LDS staging (q * sc is at most 945, exact in fp16; fold dm.x / dm.y) and run plain fp16 WMMA against fp16 activations with fp32 accumulation: no epilogue, no activation quantize pass, more precise activations; est. +15-25% (dequant costs 15-20%). Risks: prefill numerics differ from decode's int8 dp4a math (KV cache rounding), a new kernel plus an activation conversion pass; re-check KLD and the long-context identity tests (`glim_code.sh`-style) after. Other GEMM ideas: 128x64 tiles / 8 waves (211 VGPRs + scratch today).  Superseded while MMQ is on (see the Glimmer item under Features).
- [ ] [perf][prefill][dsv4] Prefill FFN time (13-50 s for the same 16384 chunk). Not SSD-bound: during 57-87 s prefills the NVMe was busy 10-11 s, ~62 GB, at
  5.5-6 GB/s while busy (the drive does 11.2 GB/s on expert-sized `O_DIRECT` reads), so a perfect reader saves ~5 s at most. The host thread
  spends 28 s of a fast prefill in `hipEventSynchronize`; what those events wait for (H2D copies or kernels) is not split out.
- [ ] [perf][prefill][swift] FN's own prefill kernel variants run ~3x the a3b-tuned ones per call (namespaces `prefill_flash::` vs `prefill_a3b::`):
  gr_up_mix 96 x 3.1 ms = 0.30 s (a3b: 160 x 1.1 = 0.17), moe_combine<10> 48 x 3.7 ms = 0.18 s (a3b moe_combine<8>: 80 x 1.1 = 0.09),
  hc_read 94 x 2.0 ms = 0.18 s (a3b: 156 x 0.7 = 0.11).  The a3b path got tuned; the flash path has not.
- [ ] [perf][prefill][swift] `gdn_chunk_kernel_wmma<__hip_bfloat16, 48>`: 36 x 23.2 ms = 0.83 s vs Q4's `<bf16, 32>` 60 x 6.3 ms (per chunk per GDN layer
  23 ms vs 6.3 ms = 3.7x for 1.5x the value heads).  The HV=48 instantiation is the slow one (decode has the same 48-heads note).
- [ ] [perf][prefill][swift] MMQ on Swift's mixed i-quants (types 42/21/22/20/17/16/18): ~2.6 s total across 3035 calls, avg 0.7-1.3 ms (Q4's formats ~1.0 s).
- [ ] [perf][prefill][swift] expert streaming: FN streams 19756 of 24447 expert activations (81%; 25.68 GiB of experts the 13.5 GiB cache does not hold,
  "RAM budget 54.32 GiB holds" them) vs Q4 4949/16305 with 0.00 GiB outside the cache.  Engine-side host time was 89.9 ms and the
  merged kernel busy is 14.3 s of the 15.2 s prefill, so DMA streaming is mostly overlapped - but this profile did not trace
  memory copies (`--memory-copy` not enabled); rerun with it to quantify the H2D volume on the critical path.
- [ ] [feat][kv][glimmer][qwen4] kv-resident streaming for other models.  Feasibility (2026-12-23, code reading only):
      * Existing: qwen4exp (`kv_stream.cu`: GPU-side slot cache + clock-sweep resolve over pinned host pools, shares batch windows) and the dense
        engine (qwen35/27B: `KvFar` first-N cells on the card, rest in `cudaHostAlloc(Mapped)` memory read through a staged copy, `src/dense/session.cpp`).
      * Glimmer (museglimmer) has neither: its own session + KV pool (`Session::kv_back`), `attn_decode`/`attn_prompt` kernels over `kv_segs()`, and only
        13 global layers grow with context (SWA layers are fixed).  Cheapest route is the dense engine's scheme (near cells on the card + a staged
        prompt-chunk copy, far cells read over the bus for decode): a `KvFar`-like view in `Attn`/`KvSegs`, a stage buffer, and a pinned alloc beside the pool;
        the pool's on-demand backing (`kv_back`/`kv_trim`) and the split-GPU mode both assume resident cells and would need to learn the far range.
      * Value is low: int8 KV is ~0.95 GiB at 128K (docs/models/museglimmer.md), ~7.6 GiB at 1M, and `--gpu-mode split` already covers 1M.  Worth doing
        only if long context on one 12 GB card matters.  Mistral5 is the separate question (line below), on hold.
- [ ] [trap][correctness][qwen4][mistral5][dsv4] trapped Blackwell kernels not yet reached: `gqa_mma` f16-accumulate MMA, qsa_prompt_union_tile (non-gfx11 only).  Audit 2026-12-23: `gdn_gating_proj` (cluster) was a silently EMPTY kernel on HIP; now the host launchers exit with a message and the kernel has the fault marker.  The two raw `__trap()` sites compiled on HIP (`sampler_split.cuh` k>kSelMax, `mmq.cuh` unused specialization) now use the marker there.
- [ ] [bug][kv][swift][serve] kv=fp8 fails to load swift (int8 works): [server] error: Swift-Flash-Next-IQ3_XXS did not load: qsa_dec_attn: shared-memory opt-in failed: invalid argument; SIGABRT in idle
- [ ] [perf][decode][glimmer][kv] Flash attention: tree windows and batched segments fall back to the decode kernels
  (`attn_mma_kernel`, on ptx_compat's emulated m16n8k16).  (The kernel test and the fp8/nvfp4 caches were done 2026-12-24.)
  Tree windows matter: drafted decode on a 25k prompt (spec 12, rocprofv3, 2026-12-24) spends ~6 s of its attention time there
  on an int8 KV and ~13 s on nvfp4 (`attn_mma_kernel<1,3,16>` 5.6 ms a launch), against ~10-13 s in the flash kernel; served
  code-25k is 41 / 37 tok/s on int8, 31 / 25 on nvfp4 (two runs).  Next step: tree masks in `attn_flash_kernel`.
- [ ] [correctness][exl3][qwen4] EXL3 4.17: run a KLD comparison against IQ4_XS.  (The speed half is done: profiled and
  tuned 2026-12-24, level with IQ4_XS, see DONE, trellis packs.)
- [ ] [perf][decode][qwen4] sm_80 mma "wide" GEMV kernels for multi-row windows (`native_mmvq_wide_*`, `native_gu_mma`, `iq4xs_mma`, `q80_mma`): AMD runs the multi-column dp4a fallbacks. NOT deferred: being measured via the served spec-3 profile (see below).
- [ ] [perf][decode][dsv4] Decode CPU experts: ~28% of the profiled window is the GPU waiting. Pool bandwidth (engine's "TIER final" line): 7 workers 48 GB/s, 13 (auto)
  61-63, 19 50. Raw AVX2 read on idle RAM: 1 thread 28, 8+ threads 75-79 GB/s (DDR5 running at 5800 MT/s, 93 theoretical). So the pool is at
  ~80% with the right worker count: at most ~20% left there. Better lever: fewer CPU experts (more VRAM for the tier; 1.1 GiB free after load).
  Not measured: spin vs compute inside the workers (no `perf` installed).
- [ ] [perf][decode][qwen4] Q6K decode (`native_mmvq_multi_kernel<Q6KTraits,2,4,1>`, 30 us x 6283, ~12%): tried a SWAR `__vsubss4` in the shim (the shim's is a per-byte
  loop; the SWAR form is identical on 262M random pairs on the GPU) - no decode speedup (90.7 vs 91.9 tok/s) and, unexplained, the row logits
  changed slightly (not timing related: AMD_SERIALIZE_KERNEL=3 gives the old bits) - reverted.  So Q6K is not ALU bound; look at memory access
  (`load_int_b2` = two 16-bit loads, 4 warps a row, 8192 one-row blocks) instead.  `#pragma unroll 4` on the block loop: no change either
  (bit-identical, 89-92 tok/s noise) - reverted.  Q6K blocks are 210 B (2-byte aligned) so 16-byte vector loads need funnel-shifts from aligned words.
- [ ] [perf][hip][decode][qwen4] other kernels still on the emulated m16n8 MMA helpers (`hip_wmma.cuh` mma_m16n8k*): QSA decode attention, gqa_mma, etc.
- [ ] [perf][decode][dsv4][mtp] Drafter: prose accepts 0.45-0.58 (1.5-1.7 tokens a round) vs 0.71-0.84 on code. Sweep `spec` (commented out in the config) and any confidence gate.
- [ ] [feat][mtp][qwen4] later: build the pack's MTP section from Strata's `mtp-Qwen4-35B-A3B-Q4_0.gguf` (blk.40, 4-bit experts) instead of basalt's Q2_0-from-BF16 and
  compare draft acceptance and decode speed.  Needs an importer to the `mtp.*` BF16 directory + manifest `tools/convert/mtp_fetch.py` writes
  (dequantize Q4_0, map blk.40.* / nextn.* names and check the layout against the HF tensors); the experts would still be requantized to Q2_0
  unless the converter learns a Q4_0 expert blob (the engine's `mtp/experts` layout is Q2_0 only).  Basalt's way (BF16 -> Q2_0) goes first.
  2026-12-24: the same importer would let `convert.py --for-pack` take an MTP GGUF as a `--drafter-file` (see DONE).
- [ ] [feat][glimmer] implement chunked prompt eval from NVFP4 code for Q4, check for other features missing from Q4
- [ ] [feat][glimmer] consider IQ4,EXL3,STQ quants instead of Q4 for less VRAM use / better speed
- [ ] [feat][glimmer][fmt] Muse Glimmer 1.5 runs on HIP from the **Q4_K GGUF** only (`convert.py --gguf Muse-Glimmer-1.5-30B-INT4-Q4_K-meta-models.gguf --no-vision [--dspark dflash-...gguf] --out X.basalt`; plan, measurements and design notes in `hip-port/glimmer-q4k-plan.md`). NVFP4 and STQ packs stay unsupported (no FP4 matrix cores; STQ kernels are stubs). Done on the Q4_K route: logits vs llama.cpp (KLD 5.8e-4 / 6e-5), DFlash 2 drafter from `dspark/gguf`, WMMA Q4_K kernels (3+ columns; 2 columns are faster on dp4a), LDS-tiled prompt GEMM, 128-row prompt windows, native-WMMA flash attention for prompt windows. Now (7900 XT, int8 KV): prompt ~559 tok/s (llama.cpp 886), decode 32 plain / `--spec 12-16` 55-57 prose, 87-92 code (llama.cpp with the drafter 46 / 61). 2026-12-22: decode attention moved to the flash kernel, +14-36% plain (see `plan-glimmer-perf.md`). Prompt windows moved to MMQ: ~523 -> ~635 tok/s; the fp16 prompt GEMM item above is superseded while MMQ is on.  Unsupported on this route: see the item below.
  - [ ] [feat][glimmer] Unsupported on this route: vision, gpu-mode split, `--kv nvfp4` untested; a converter unit test for `arch/museglimmer.py`; prefill windows are capped at 128 rows (drafter ring / head scratch sizing).
- [ ] [perf][decode][dsv4][exl3] evaluate if exl3 would be a 'free' win due to idle gpu time to absorb the higher decode costs
- [ ] [perf][dsv4] Not looked at: per-function CPU profile; the run-to-run ffn swing.
- [ ] [feat][fmt][qwen4] Never measured on this card (no Qwen4-35B-A3B GGUF in these quants here): IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M, Q2_K, Q3_K, Q4_0, Q5_0, Q5_1, IQ4_NL (basalt has `Fmt<>` for all of these; Strata's RDNA file covers Q4_K/Q5_K/Q6_K/IQ4_XS/IQ3_S/Q8_0). If one turns up: convert with `--sections-from <IQ3 -mtp pack> --compat-bf16`, run the served A/B, check the tail list (`DM_PAIRS`) covers its gate/up+down pair.
- [ ] [correctness][hip][mistral5] decode windows are not bitwise invariant to their row count, so `--diag-batch-check` fails on HIP
      (every window: logits differ, median 0.7, max 4; a pick differs in 14 of 288) and `docs/architecture/batching.md`'s bitwise claim
      does not hold here.  Not a slot bug: one session's 3-row window against the same 3 rows fed one at a time differs by 0.6 too.
      Kernels round by column count (block 0 already differs by 1e-7), and the q8_1 rounding of the second sparse attention's output
      and of the MoE latents grows that.  Fix = row-count-invariant products; only worth it if exact replay matters (see DONE,
      2026-12-24, for the method).
- [ ] [feat][mistral5] kv streaming (`--kv-resident`).  Checked 2026-12-23 (code only): not in basalt's mistral5 (flag not accepted; `--kv fp8|int8` only).  Low need:
      the pool is ~6.4 KB a position (docs/models/mistral5.md), ~0.8 GiB at 128K, ~6.4 GiB at 1M.  If wanted it is the same work as the Glimmer note above (a far-cells view
      in the sparse attention, a pinned alloc beside the pool, `kv_back`/`kv_trim` learning the far range).  Strata's NemoChonk has none either (KV quant bf16/q8_0/q4_0,
      a KV split across two GPUs, elastic VRAM); its `--kv-resident` for Inkling (docs/BATCHING.md: a 32K window in VRAM, each slot's whole K/V pinned in RAM) is the design reference.
- [ ] [feat][mistral5][mxfp8] check https://github.com/android-imdad/Carnelian/releases/tag/v2026.12.6, see if any of their mistral optimizations are useful to adapt to basalt
- [ ] [correctness][mistral5] `mistral5_kernels_parity` passes on HIP after the Dec 20 rebase, but three NVIDIA-frozen hash checks are skipped there: the second `stream_step` read (`a1`) and its q8_1 codes (a0 and the stream write match after explicit `__fmaf_rn` in `step`/`step_rows` and the `t`/`ss` chains), and the taps==4 hashes of `gdp_conv`/`gdp_prep` (`conv_prompt_parity.hpp`). Their FP64 and GPU-vs-GPU checks hold; find the contraction/expf pattern that reproduces them. `gdp_scan_prompt` now bit-matches all frozen hashes (explicit fma chains), and `q8_1_put` uses `x * rcp(d)` like the fast-math `native_quantize_q8_1`. The two-GPU tensor-parallel (`tp_sync.cuh`, `tp_allreduce`, `tp_head`) and Mistral 5 peer-exchange code compiles on HIP now (atomics at system/agent scope, `wall_clock64` timers) but is untested: this machine has one card. `NVFP4` window GEMM, `fp4_dense` TMA kernels and the `__grid_constant__` tensor-map kernels stay unported (stubs / empty qualifier).
- [ ] [feat][fmt][qwen4] IQ3_XXS's own tail is also formats-off (down IQ3_S/21 is not in DM_D_FMTS) but silent: every expert is resident there, so it does not matter.
- [ ] [perf][prefill][qwen4] `mul_mat_q` (src/prefill/mmq) - ~440 ms, ~43% of prefill GPU; tuning so far: J=112 now runs two x-tiles a warp (-16..20% on that
  tile, bit-identical; J=80 measured slower with it).  Findings: the products, not the weight-tile loads, are ~2/3 of a call (ablation
  with `BASALT_MMQ_ABLATE` 1/2 in mmq.cuh - the call mix changes with routing, so compare per-(type, J) averages); only ~19% of the
  int8 WMMA peak.  Each 16x16 tile pays ~28 VALU (cvt, scale, fma) + 4 dB LDS reads per 2 WMMAs, one block a CU (LDS 53 KiB of 64) with
  barriers between load and compute, so nothing overlaps.  Ideas: halve tile_x per sync (32 KiB blocks -> 2 a CU), prefetch the next
  weight tile into registers during the products, fold dA*dB once per j-tile instead of per element, I=64 tiles.
- [ ] [correctness][qwen4] bit-level compare against CUDA is not possible (different kernels); per-layer residual dumps would localize sub-noise bugs.
- [ ] [correctness][hygiene] ~~4 bf16 products still go to hipBLASLt (K or pointer alignment misses `gemm16_fits`).~~  Does not reproduce on the CLI
  FN w16671 path (2026-12-17): 1502 GT trace calls == 1502 gemm16 launches, zero blas-ish kernels in the profile.  If it is
  still true anywhere it is the decode-window path or older binaries - re-verify there before spending on it.
- [ ] [feat][kv][decode] try to avoid the fp16 conversion of the INT8 KV: every attention kernel expands the codes to fp16 in LDS (`v_expand8`, union `expand()`) before the
  WMMA.  RDNA3 has an int8 WMMA (`wmma_i32_16x16x16_iu8`): QK^T could run on the codes directly (scale per 64-dim group applied to the partial sums,
  Q quantized to int8) and skip the expand pass and its LDS traffic; PV needs P quantized (or stay f16 for V).  Costs accuracy - compare logits.
- [ ] [feat][kv][qwen4][swift] look into other KV formats for AMD: Q8_0 (32-value groups, inline fp16 scale; basalt's INT8 KV is 64-value groups with separate scales and
  offset-binary bytes), Q4 / int4, and an AMD form of NVFP4 KV (the union/split-D kernels and `kv_stream` are still emulated or trapped
  here; decode attention is native since 2026-12-24).  Smaller KV matters at long context; check quality and the 64 KiB LDS limit for each.
- [ ] [perf][prefill][kv][qwen4] `--kv nvfp4` reads prompts ~35% slower than int8 (26k prompt: ~2300 vs ~3500 tok/s, 2026-12-24):
  `prompt_attn_warp_kernel<2, true>` (emulated MMA) takes 3.5x the INT8 `union_attn_kernel_wmma`'s time.  Give the union kernel
  an NVFP4 decode stage, as `verify_attn` got.  Only matters if nvfp4 is used (opt-in; int8 is the recommended format).
- [ ] [bug][serve] a thinking-budget wrap-up stalls long requests (seen 2026-12-24 on glimmer, `prompt-cache: 0`, 25k-token prompt,
  600-token reply + 512 budget): at "thinking budget reached (512 tokens), wrapping up" no token appears for ~90 s (twice a prompt read),
  then generation resumes at full speed.  Not reproduced with the prompt cache on; not looked into.  It drags down `bench.py` gen speed
  when a model reasons with thinking off (use `--allow-reasoning`).
- [ ] [perf][prefill][mxfp8] `prefill::mxfp8` (gfx1100, `src/prefill/moe_mxfp8.cu`) is correct but slow (~1 TOP/s on the MXFP4 products, measured before c7f946a39; `kNS = 1` still at moe_mxfp8.cu:25 on 2026-12-23, re-measure first): double-buffer the W8 weights (kNS=1 now) and drop the per-MMA scale shuffles (hoist them out of the k32 loop).
- [ ] [feat][perf][mxfp8][mistral5][glimmer] `mx8_dense` (TMA + block-scaled MXFP8 MMA dense product): stubs on HIP (`*_fits` false, callers fall back to `native_mxfp8_mmvq`).  Potential: fp16 WMMA over the
      MXFP8 blocks like `moe_mxfp8.cu` (e4m3 codes -> fp16 exactly, scale per 32 block).
- [ ] [feat][perf][mxfp8][mistral5] `native_mxfp8_full32` (declines on HIP) and the integrated-GPU `mx_mmvq_cpasync*` kernels (`kCpAsyncOk` false): plain MMVQ runs.  Low value on a discrete card.
- [ ] [feat][dsv4] `dspark_moe` / ds41 attention on HIP use the compat cp.async helpers; `ds41_attn_mqa_parity` `drafter f16/f32 T4` fused-Q8_1 mismatch on tiny-magnitude data is uninvestigated (KNOWN_FAILING_TESTS.md).
- [ ] [correctness][glimmer] `prefill_native_bf16_test` (new upstream, `Gemm::native_bf16`: Q6_K -> f16 gemm -> bf16): 1972 one-ulp differences, uninvestigated.
- [ ] [feat][qwen4] `gdn_window` `rec_tree32`, `dec_gdnf` fused recurrences and the qsa cluster top-k (`query_active_clusters` -> `kUnsupported`): thread-block clusters, no RDNA3 form (no DSMEM); the unfused path runs.
- [ ] [feat][mistral5] `--gpu-mode tensor` two-card TP2 (`plan_tp2`, `gdp_scan_tc`, `prefill_tp2_ops`, `tp_ops`, `tp_ar_wire`): refused with an error on HIP; every `asm` there is `BASALT_HIP_BODY_UNPORTED`.  Single-card box, so low.
- [ ] [feat] `vmm::alloc_host` all-devices form is a stub on HIP.
- [ ] [perf][decode][qwen4] native packs (thin, spliced, trellis) never have the GPU read missed experts over PCIe:
  decode shows `pcie=0.0%`.  Cause: the device-planned MoE tail marks each routed expert as VRAM or CPU only, and
  `ExpertDispatch` takes the PCIe share only in its host-planned branch.  `--exp dm_tail=0` turns the tail off:
  a Gyro (TQ2_T) Flash-Next thin pack went 34 -> 41.5 t/s with 4-9% of routed experts over PCIe (RTX 5060 Ti + 8-core
  Zen+, CUDA, 2026-12-24, MTP, 8 x 500 tokens).  An IQ3_XXS Flash-Next thin pack went 45.5 -> 49.3 t/s
  (7-12% over PCIe; 32k context).  Still to do: teach the device plan the PCIe share, or pick the host
  plan by itself where it is faster.  Not measured on HIP or on a fast CPU.  STQ's per-expert layout is excluded from
  the PCIe share as well (`has_per_expert`).
- [ ] [perf][decode][qwen4] `--exp pcie_admit=1` (with `dm_tail=0`): an expert read over PCIe takes a less used one's VRAM
  slot, beside the swap rounds (`=2`: in their place).  Gyro (TQ2_T) Flash-Next thin pack, 4 server starts each, 8 x 500
  tokens, MTP, RTX 5060 Ti + 8-core Zen+, CUDA, 2026-12-24: 42.0 -> 49.8 t/s, CPU share of routed experts 11.8 -> 10.4%.
  `=2` gained only 3%; `pcie_admit_margin` 0 is like the default 0.5, 4 and up lose the gain, `adapt-decay` 0.97 loses it.
  Long prompts answer correctly; their decode rate was not measured properly.  Still to do before it can be a default:
  greedy and quality checks (the GPU and CPU round differently, so placement changes a row's bits), an IQ pack, a fast
  CPU, more than one slot or card, and a HIP build.
- [ ] [perf][decode][exl3][qwen4] the STQ packs with a rate per expert (2.0 and 3.0 bpw, spliced `-same-*` packs) miss
  far more than their slot count implies: with the same experts asked into VRAM (shipped profile) the hit rate is 77-78%
  against 89% at 5,900 and 32-38% against 55-57% at 1,024, and decode falls to about half on the short code and edit
  prompts (RTX 5060 Ti, CUDA, 2026-12-24).  STQ 4.0 (one rate everywhere) behaves like the others.  Cause not found:
  `--prefill 256`, which more than halves the slots the prompt path borrows, left the first requests' hit rate as it
  was.  Unchecked suspects, from reading code: per-expert layers skip the tail trades (`serve/kv.cpp`) and swap an expert
  in only where its blob fits the slot (`serve/tiers.cpp`).  Not checked on HIP.
- [ ] [bug][fmt][exl3] `convert.py --sections-from BASE --exl3 DIR` crashes with a thin BASE (`ValueError: 'experts' is
  not in list`, `from_exl3` writes `experts` and `gguf` only where BASE has them), after writing the other sections.  A
  full pack as BASE works.  Make it work or refuse at the start.

## Deferred (parked on purpose)

- [ ] [deferred][perf][glimmer] drafted decode, solo: the verify windows use tree drafting, so their rows read their own keys and
  run `attn_mma_kernel<1,2,16>` (one row a block, ~105 us a layer), not the flash kernel: 7-8% of kernel time on 2026-12-24,
  so even twice as fast is under 5% of t/s.
- [ ] [deferred][perf][glimmer] `attn_prompt` on HIP runs `attn_decode` per row and upstream's staged-KV prompt path is bypassed (15
  `prompt staged` checks in `museglimmer_kv_nvfp4_parity` fail by design).  Parked 2026-12-24: no pack that runs on this card reaches it.
  `attn_prompt` serves only non-Q4_K packs; the STQ pack here loads and fails on the first prompt ("STQ-Trellis packs are not supported
  on HIP"), NVFP4 packs are unsupported on RDNA3, and Q4_K packs read prompts in decode windows on the native-WMMA flash kernel
  (`session_q4k.cpp`).  An MXFP8 pack (none on disk, not checked) would be the only other way in: set `Attn::flash` there first.
- [ ] [deferred][mistral5] vocab-proxy head (`mx_vhead`, HIP: `mx_vhead_supported` returns false).  Parked 2026-12-24 after profiling: it
  applies only to an MXFP8 head, and the only mistral5 pack here (NemoChonk-thin-mtp, GGUF quants) has a Q6_K head.  That full head
  (262144 rows, ~1.0 ms a pass at ~650 GB/s) is 4.5-5% of decode kernel span with MTP and 8-8.6% with `spec 0` (served, rocprofv3,
  code and prose; `~/tmp/llama-ab/basalt-item6/`), so a proxy head could gain at most ~3% with MTP, ~5.5% without, less the ~0.2 GiB
  it takes from the expert tier.  If an MXFP8 pack or a no-drafter workload turns up: for Q6_K, `q6k_vhead` already compiles on HIP
  (no `__CUDA_ARCH__` stubs; untested there for this use) and is the cheaper route than porting `mx_vhead`.  Bigger in the same
  profile: MoE gate/up and down (~35-40%), `step_rows_kernel` (~8%, one launch a row), and a 32768-row BF16 product (~4.5%,
  probably the MTP draft head).
- [ ] [deferred][qwen4][trap] `mid_chain`: a GDN layer's qkv/z projections + recurrence + output projection as one persistent kernel (sm_90+; replaces ~3 launches in each of the 30 GDN layers). Why not now: it is built on dense_tc (wgmma/TMA), so it needs an AMD WMMA dense kernel first; a persistent kernel needs every CTA resident and hands phases over through global counters (design is one CTA per SM for 170 SMs, the 7900 XT has 96 CUs: new deadlock/abort-word risk, and it must stay bit-identical to dense_tc's order); and our launch-removal tests saved only each removed kernel's own time (~1.5 us), so the gain is unproven. Revisit if the spec-3 profile or a gap analysis shows inter-kernel idle dominating.
- [ ] [deferred][qwen4][trap] `attn_chain`, `qsa_mid`, `qsa_select_cluster`, `gdn_window` cluster paths (sm_90 thread-block clusters). Why not now: AMD has no clusters / distributed shared memory, so each needs a different synchronisation design (global atomics or a CTA-per-unit rewrite), they touch only the 10 attention layers' launches, and no measurement says the separate kernels cost much.
- [ ] [deferred][qwen4] `dense_tc_*` wgmma/TMA-ring dense Q8_0 and `dense_sk_q8` (wide windows on int8 mma.sync). Why not now: a wgmma/TMA port makes no sense on RDNA3; the real question is Q8_0 dense speed, which runs at ~410 GB/s (60% of peak, 1.5-1.7 ms/token). Strata's equivalent kernels (native_q8_0_packed + small mmvq) total ~1.37 ms on IQ4_XS vs our ~1.68, i.e. ~0.3 ms/token (~3%) and Strata is slower end to end, so it is a modest, AMD-specific kernel job (the rdna_q80_dpp / wmma_t8 kernels are the reference), not a port. Do after the MoE-down kernel.
- [ ] [deferred][qwen4] TMA expert streaming (`expert_tma`, `expert_tile`, dec_moe_share). Why not now: AMD has no TMA/mbarrier bulk copies, the grouped expert kernels already run at 390-490 GB/s (gate/up); the lagging one is expert DOWN at 280-340 GB/s, which is a plain kernel-tuning job (candidate: next after the spec-3 profile).
- [ ] [deferred][qwen4][perf] PDL (`pdl_wait` / `pdl_launch_dependents`, no-ops on AMD). Why not now: no AMD equivalent; the 2-5 us "gaps" in rocprof are mostly profiler overhead (see LLM-INDEX), and removing a launch saved only its own time.

## Notes (context, not work)

- [note][qwen4] NOTE (2026-12-16): the "91.9 tok/s" decode figures below came from prompt p_c, where the prompt-lookup (suffix) drafter happened to hit; that prompt
  swings 76.6 greedy / 90.8 sampled with it on.  Real plain decode on the 7900 XT (code/prose prompts, drafting off) is ~78 tok/s greedy AND sampled
  (temp 0.5 / 1.0, top-k 20 or off: 75-79) - there is no sampler slowdown.  Strata's no-spec is 94 (code) / 88 (prose), so plain decode is ~17-20%
  behind; with MTP spec 3 basalt is already at par (142 vs 146-148 code, 108 vs 109.5 prose).  Profile decode on the code/prose prompts, not p_c.
- [note][qwen4][decode] Plain decode profile (code prompt, drafting off, rocprofv3, 2026-12-16): ONE token = 1090 kernels (~27 a layer), 14.4 ms wall under the profiler.  Idle
  gaps between kernels: 84k gaps of 2-5 us (avg 3.6 us, ~660 a token = ~2.4 ms/token, 16% of the decode region), kernel union busy 77%.  CAUTION: rocprofv3 inflates these - the profiled run was 15.2 ms/token against 12.7 ms
  unprofiled, i.e. ~2.5 ms of profiler cost, about the size of the measured gaps - so the real launch gap is at most ~1.6 ms (12.7 wall - 11.1 busy) and
  probably less.  Kernel busy time (~11.1 ms/token) is the bigger target: reaching Strata's 94 tok/s (10.6 ms/token) needs kernel efficiency, not just fewer launches.  Per token: native_small_q80 150 x 15.8 us (16%,
  ~35% of bandwidth), hc8_down+hc8_up 81+81 x ~12 us (13%), Q6K mmvq_multi 61 x 30 us (13%), native_quantize_q8_1 111 x 2.7 us (fuse into the producers),
  bf16 mmvf pair/multi 40 x 24 us, MoE gu/down multi, route_plan_few 40 x 11 us, gdn_commit_* 3 x ~200 us per token (the commit kernels, ~5%).
- [note][qwen4][decode] Strata comparison (2026-12-16, same model, no-spec, rocprofv3 kernel trace of a 150-token window; Strata 9.38 ms/token busy, 1172 launches/token, 94 tok/s
  unprofiled; basalt 1090 launches).  Strata's profile: `~/tmp/llama-ab/qwen4-nospec-1216/` (made with `bash ~/tmp/llama-ab/prof-strata.sh TAG CFG`; the
  config's `exe` must be the rocprof wrapper `~/tmp/llama-ab/qwen4-prof-tools/rocprof-engine.sh`, which reads STRATA_PROF_OUT - a plain server run under
  rocprofv3 never writes the engine's trace).  ms/token basalt vs Strata (basalt's sum overcounts a little, its second stream overlaps):
  MoE experts gu/down 2.52 vs 1.38 (+1.14; basalt native_down_multi ~28 us vs Strata native_down_lds ~14 us, gu 26-31 vs ~20), bf16 matvec 1.11 vs 0.44
  (+0.67), hyper-connection 2.17 vs 1.62 (+0.55; Strata gr_down_q8_fast is 7.2 us vs our hc8_down ~10.5), Q8_0 dense 1.88 vs 1.45 (+0.43; Strata runs a
  PACKED layout - STRATA_Q8_PACKED, 18.9 us big / 3.6-5 us small kernels - the 34-byte Q80Block cannot take 16-byte loads), GDN 1.00 vs 0.72 (+0.28),
  Q6K 2.01 vs 1.77 (+0.25; Strata's rdna_q6k is also ~29 us a launch, so Q6K is NOT the gap), attention equal, routing -0.18.  Order: MoE gu/down, bf16
  mmvf, hc8_down, Q8_0 packed layout.
- [note][qwen4][decode] Result of today's decode work (hc8_down + sub16 down), 3 seeds sampled temp 1.0 top-p 0.95 top-k 20, 600 tokens: plain 77.7 -> 83.1 code / 78.6 -> 83.7 prose;
  MTP spec 3: code 142.1 -> 152.0 tok/s (accepted 0.80, 2.39 tokens/round), prose 108.0 -> 113.5 (Strata: 146-148 / 109.5).
- [note][qwen4][decode] CORRECTION (2026-12-16, late): the "plain decode ~83 tok/s" baseline used all day came from the CLI (`--spec 2 --suffix-draft 0`), which runs every token as a
  2-row verify window; the user's rule is to measure through `basalt serve`, so ignore CLI plain numbers.  Served with `"spec": 0` on the PLAIN pack
  (bench/bench.py, 5 runs after one discarded warm-up, temp 1.0 / top-p 0.95 / top-k 20, 600 tokens): code 101.2 tok/s (100.9-101.7), prose 100.5 (99.3-100.7),
  very stable.  Strata no-spec, same card: 94 code / 88 prose.  So basalt plain decode is AHEAD of Strata (+7% code, +14% prose), and the per-kernel gaps (MoE gate/up,
  bf16, hc8, Q8_0) are not showing in the end-to-end number.  The MTP pack with spec 0 (drafter loaded, unused) is slower and noisy: code ~100 but prose 68-100;
  its cost (drafter memory / expert cache?) is a todo.  bench_mtp.py "off" rows serve the plain pack (`--off-pack`).  The kernel changes of today stand (bit-identical).
- [note][qwen4][decode][historical] superseded by the 2026-12-16 served baseline and the CORRECTION above (plain decode is now ~101 tok/s): decode was 50-54 tok/s vs Strata's ~94 (no spec).  Found: HIP's `__byte_perm` is a ~15-op software loop, and the IQ4 table lookup
  (get_int_from_table_16) used it - `native_down_multi_kernel<23>` was 27% of GPU time.  Fixed in two places: the lookup now uses
  `v_perm_b32` (iq_kernels_vecdot.cuh) and the shim redefines `__byte_perm` through `v_perm_b32` (cuda_runtime.h; exact for every selector - a nibble >= 8
  (sign replicate) gets a fix-up after the perm, checked against the PTX semantics on 262M random inputs).  Now 87.5 tok/s, bit-identical logits.  Remaining top (GPU 1.6 s / 128 tok):
  [verify_attn now native WMMA (INT8 path; FP4 path still emulated): 100 -> 30 us, no scratch spill, decode 91.9 tok/s, logit drift 0.12 vs the
  emulated one on prompt c.]  Q6K mmvq multi 12% (31 us x 6283), native_small_q80 11% (15k launches), verify_attn 8% (115 us), hc8_down+up 13% (8.3k launches
  each), native_gu/down<18,21> 12%, bf16 mmvf 7%.  Launch count (~990 a token) is itself worth a look.
- [note][swift][prefill] Flash-Next (Qwen3.8) prefill profile basis 2026-12-17: `bin/basalt --model Swift-Qwen3.8-Flash-Next-IQ3_XXS-mtp-dflash2.basalt --tokens-file data/bench/prefill.ids
  (16671 tokens) --kv int8 --max-context 32768 --max-new 8` under `rocprofv3 --kernel-trace --stats` (results DBs in
  `~/tmp/basalt-prefill-1217/{fn,q4}/`), same command on the Qwen4-35B-A3B IQ3_XXS pack for the baseline.
  **FN 15190 ms = 1097.5 tok/s vs Q4 4775 ms = 3491 tok/s** (Q4: 2 chunks, FN: 1 chunk of 16896 - FN's 2.33 MB expert blobs raise the
  auto cap to 32768).  FN geometry from the GGUF: 48 layers, 24 q heads / 2 kv heads, key 256, 512 experts (10 used), ff 640,
  ssm state 128 / group 16 / time_step_rank 48.
- [note][hygiene] Note: ROCm reports `hipDeviceAttributeMultiprocessorCount` = **42** on this 84-CU card (rocminfo says 84; HIP counts half -
  hypothesis: wave32 slots).  Everything grid-sized off `cudaDevAttrMultiProcessorCount` sees 42; the tuning so far was measured
  with it, so treat as a hypothesis, not a known loss.
- [note][hygiene] Note: the two startup warnings are benign on HIP - the "CUDA 12.0 headers / 71726.43 runtime" check compares CUDART_VERSION with
  `hipRuntimeGetVersion` (ROCm's version in CUDA format; `load/sources.cpp:38`, cosmetic), and "mid_chain: device not covered"
  x2 is the sm_90+ persistent GDN kernel (needs 101376 B optin smem, RDNA3 has 64 KiB) warning once per compiled variant
  (default + `mid_chain_a3b.cu`); both already deferred items.
- [note][dsv4] DeepSeek V4.1 Flash profile 2026-12-21, `configs/basalt-deepseek41-mix128g.json` (pack with the DSpark drafter grafted in at 23:23), 7900 XT, 265K, 9100 Pro (PCIe 5 x4).
  Placement: 7.4 GiB weights + 10.8 GiB VRAM expert tier (41 of 384 experts a layer), 79.6 GiB of experts in RAM, 3240 experts (21.3 GiB) on SSD.
  Unprofiled, served (`bench.py`, 600 tokens, thinking off): code ~50 tok/s (accept 0.78), prose ~41 (0.55), code-25k 35 -> 47 -> 53 over three runs
  as the expert cache warms. Cold 17.5k-token prefill 52 s = **337 tok/s**.
  Under `rocprofv3 --kernel-trace --memory-copy-trace` (server `--engine-bin` wrapper, SIGINT to flush): prefill speed unchanged (51.8 s), decode ~18% slower.
  - Prefill (two 17.5k runs): GPU idle roughly half of it. GPU time: `mul_mat_q` 11-15 s, `mqa_tc_fused_kernel<true>` 7.9-8 s (440 x 18 ms).
    The engine's own split for a 16384 chunk: attention 10.5-12 s, ffn 8-69 s (same prompt, swings run to run), Engram ~0.5 s (not a factor).
  - Decode (code prompt, 300 tok, 7.3 s): ~3.9 s of GPU kernels, ~2 s of `wait_word_kernel` (GPU waiting on the CPU experts), ~1.4 s of
    gaps (partly profiler). CPU pool 13 workers, ~60 GB/s. Expert cache hit 55-60% warm. Top real kernels: `native_gu2<19,19,160>` 0.7 s
    (150-170 us x 4136), `native_q4k_wmma` 0.4 s, `mqa_tc_partial` 0.3 s; the rest is a long tail.
