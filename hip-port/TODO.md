# HIP / RDNA3 port - todo

Tags: [bug] crash or wrong result, [warn] warning/log problem, [perf] speed, [feat] not implemented, [deferred] parked on purpose,
[correctness] verification/hygiene, [note] context only (not work).  Model tags: [qwen4] [swift] (FN) [glimmer] [mistral5] [dsv4] [exl3] [mxfp8].
Area tags: [serve] [cli] [mtp] [dflash2] [prefill] [decode] [kv] [fmt] [trap] [nas].  Items are in priority order, top to bottom.

## Todos (higher priority first)

- [ ] Upstream paths the merge turned off on HIP, each to port or make bit-exact: the Q4_K / Q5_K multi-column row
      kernel (`launch_kq_rows`, other bits), museglimmer's 8-row `attn_mma_kernel` (other bits, and 72 KB of LDS for an
      fp16 tree).  Looked 2026-12-28: neither is worth porting by itself.  `launch_kq_rows` only takes rows of 5, 9 or 24
      256-column blocks (K 1280, 2304, 6144) and no model on disk has one (3, 6, 12, 16, 48; 16, 26, 78; 2, 8, 16).  The
      8-row kernel only serves batched segments of over 4 rows and 4096 keys, which would go to the flash kernel if the
      batched-reply item below is fixed that way.
- [ ] mistral5 (NemoChonk): draft acceptance fell after the merge (0.68 -> 0.61 on the 25k prompt, 0.67 -> 0.54 short;
      generation ~11% slower with drafting). With drafting off both builds generate equally fast, so it is the numbers,
      not kernel speed; the source of the change is not found.
- [ ] Check the `BASALT_HIP_NO_CONTRACT_SOURCES` entries moved to upstream's successor files with the parity tests.
- [ ] New upstream paths with no HIP body (they take the older path or refuse): INT8 `moe_iq` prefill, deepseek41
      `index_weights_kernel`, the `qsa` prompt stream, the CUB panel screen in mistral5, the i8 planes dispatch.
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
  in only where its blob fits the slot (`serve/tiers.cpp`).
  On HIP (7900 XT + 265K, 2026-12-25, the NAS's packs, configs and prompts) the hit rate is as low (78% and 80% against
  93% with 5,900 experts asked into VRAM, 42% and 49% against 58% with 1,024) but costs far less speed: STQ 2.0 code
  132 tok/s against EXL3 2.0's 154 (NAS: 53 against 126).  Results: `~/tmp/llama-ab/trellis-1225/results.txt`.  Gyro
  thin packs read misses from the mapped GGUF: with it not in page cache they ran at half speed.
- [ ] [perf][decode][mistral5][serve] NemoChonk slot investigation (the user wants to use several slots if they are fast
  enough).  Measure 1, 2 and 4 slots, MTP and `spec 0`, with per-request speed, VRAM and squint's health; 4 slots will
  likely need a smaller `max-context` (~64k; it is per slot).  Known, 2 slots, `max-context 150000`, 2026-12-24, total
  tok/s from 1 -> 2 slots: MTP 116 -> 151 code, 113 -> 140 prose; `spec 0` 94 -> 138, 94 -> 137 (DONE).  4 slots passes
  `--diag-batch-check`; its speed was never measured.  The card ran nearly full and squint crashed once.
- [ ] [perf] do a code-25k benchmark on each model, with max context = 50k, that we support at max-running 1 to as high as we can get without aggregate decode performance suffering.  if turning off drafting seems to help at higher counts, test that too.  at the highest parallel we support, do a profile and report findings as far as what could help with performance.   if there are already existing results from a recent build for some of these benchmarks, you can use those instead of redoing them
- [ ] [correctness][kv][mistral5] `--kv-resident host` runs on HIP since `map_host`; its output is not yet shown
      bit-identical to the resident cache, and its decode cost is only rough (2026-12-28).  See
      [plan-glimmer-kv-stream.md](plan-glimmer-kv-stream.md).
- [ ] [perf][kv][glimmer] host KV decode at long context (2026-12-28, 141k tokens): drafted 77 -> 48 tok/s, undrafted
      26 -> 12.  Each window copies about 1 GB; only part hides behind compute (+34 ms a drafted window of a 52 ms copy).
      First check whether HIP runs that `hipMemcpyAsync` from mapped host memory on SDMA or as a compute blit.
- [ ] [perf][kv][glimmer][mistral5] A resident size for `--kv-resident` (~50k, user 2026-12-28): the first N positions
      stay in VRAM and the rest go to host memory, so a context under N costs nothing.  Today `host` slows even `code`
      (drafted: Glimmer 81 -> 78, NemoChonk 113.6 -> 110.8 tok/s), neither engine takes a number, and Glimmer's `auto`
      (what its config uses now) splits by whole layers.  On a model with sliding-window caches, N concerns only the
      non-sliding (full-context) caches; the sliding ones stay as they are.
- [ ] [perf][decode][mistral5] Better multi-slot throughput, after the investigation.  Leads, none profiled: MTP's gain
  falls from ~1.2x to 1.02-1.09x at 2 slots (narrow or drop drafts when several slots decode, if that measures faster);
  long prompts gain nothing (two 25k prompts: 38 s together against 39 s one after the other, the first decoding at ~29
  tok/s while the second is read); each slot reserves the full `max-context`.  Comparison, not like for like: Carnelian
  v2026.12.14 claims 2.1x at 4 slots, 2.9x at 8, 3.7x at 16 (7900 XTX, IQ3_XXS); basalt's `spec 0` gets 1.46x at 2.
- [ ] [perf][decode][glimmer] Port Strata's `k_hip_wmma_q256` (`engine/src/glimmer/hip/glimmer_hip_wmma.cuh`) for drafted
  windows: one WMMA core with a per-type unpack (`Quant256Traits`: Q2_K..Q6_K, IQ1, IQ2, IQ3, IQ4_XS).  Today only Q4_K
  has a window kernel; `q4_product` (session_q4k.cpp) multiplies the other types 8 columns a `iq_mmvq` / `native_mmvq`
  call, and IQ3_XXS drafted code runs 50 tok/s against Q4_K's 79-80 at about the same acceptance (2026-12-25; the gap
  is not profiled).  Needs a parity test per type, and drafted against `spec 0` bits (a WMMA sums in another order than
  the one-column kernel: see the Glimmer chat item).  Check which other models' windows reach the same kernels.
- [ ] [perf][prefill][mistral5] NemoChonk prompt scan: `gdp_scan_prompt_kernel` is 9.4% of prefill kernel time (CLI,
      16.7k tokens, 2026-12-24).  The window path's `gdp_scan` measured 2.2 ms against its 3.3 (2048 rows x 24 heads,
      2026-12-20): give `gdp_scan` a conv row stride and use it on the HIP prompt path in place of `gdp_gram` +
      `gdp_scan_prompt`.  Expected ~3% (under the 5% bar, small change).  Strata's wave kernel only if the scan is still
      over 5% after that.  Nothing built or measured yet: see [plan-nemo-scan.md](plan-nemo-scan.md).
- [ ] [perf][decode][stq][exl3][qwen4] Small, output unchanged: the STQ / Gyro-L grouped down kernel reads its codebook
  from global memory; stage it in LDS.  Estimated ~2% of decode on those packs (33 vs 24 us a launch against IQ3's,
  DONE).  Watch the 64 KiB LDS limit and load every option of that path.
- [ ] [correctness][mistral5] the prompt read is not bit-identical across chunk lengths: greedy `spec 0` output on
  `data/bench/prefill.ids` differs between a 16384 and a 4096 chunk (2026-12-26, repeatable per length, also on a binary
  from before the 16-bit dense products).  Not localized; see the output identity notes in CLAUDE.md.  A cached prefix
  splits a prompt into other lengths, so cold and cached replies may differ too (not checked).
- [ ] [perf][decode][qwen4] Batched decode: 290 tok/s at 8 slots undrafted against 101 alone, and Carnelian claims about
  twice that at 10 (2026-12-28).  Profile at 8 slots, then port what applies of its wide-batch kernels; its other decode
  and serving items follow ([plan-carnelian-port.md](plan-carnelian-port.md)).
- [ ] [glimmer] make a pack for glimmer GSQ-RCO and get it running and optimized.
- [ ] [glimmer][exl3] make a pack/gguf for https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-4.0bpw and get it running
- [ ] [correctness][glimmer] Batched replies are not bit-identical to solo ones (served Q4_K, 2026-12-28: temp 0, 8
  prompts of 300 tokens, thinking off, cold, a fresh server per pass).  2 and 4 slots drafted and 8 undrafted: replies
  split at tokens 6 to 213 after agreeing within 0.15 in logprob (median about 0); the first token differs by up to
  0.045, so prompt reads under load differ already.  The same with the batch buffers at their old width (8 undrafted),
  so not from that fix.  Solo repeats are bit-identical, concurrent ones are not (5 of 8): batch make-up follows arrival
  times.  `batch_draft` (four slots, 16-row windows) shows more: the same pick's logprob up to 0.6 nats apart batch
  against alone, and drafter confidences 0.3395 against 0.3336, the same with `BASALT_GLIMMER_MMQ=0` and
  `BASALT_Q4K_WMMA=0`.  Not localized.  Candidate, untested: batched segments take `attn_mma_kernel`, lone windows the
  flash kernel.
- [ ] [bug][glimmer] Pack tests that now start on 20 GB and fail, the same at 64 and 128 batch rows (2026-12-28).
  `draft` (12): lookup windows of 17-64 rows do not give the regular blocks' logits or the reference's draft ids (same
  with `BASALT_GLIMMER_MMQ=0`, `BASALT_Q4K_WMMA=0`, `BASALT_GLIMMER_PROMPT16=0`; only `spec` 16 and up reaches that
  width).  `skip_resume` (4): a stopped first read reports 1024 rows, the Q4_K window, where the test expects whole
  4096-row chunks.  `batch_draft`: its eight slots at 1024 context run out of KV pool (48 MiB free, 116 needed).
- [ ] [perf][kv][glimmer] The KV pool limits drafted slots from 5 on (16k context, `code`, 2026-12-28): 6 slots decode
  about 5 at a time (148 tok/s in all, 173 with `BASALT_GLIMMER_PROMPT16=0`), 8 about 5 (144 against 161).  The main and
  side scratch's 16-bit buffers take ~116 MiB more than MMQ's alone would.  `--kv-resident auto` spills only when one
  full context does not fit, never for more slots.
- [ ] [perf][mtp][serve] Look into turning drafting off above X running slots (user, 2026-12-28), per model.  Measured:
  Qwen4 IQ3_XXS drafted against `spec 0`, all slots' tok/s: 1 slot 173 / 101, 2: 230 / 160, 4: 246 / 247, 8: 307 / 290.
  Glimmer `spec 0` at 8 slots does 150 against 81 drafted alone.  NemoChonk's MTP gain falls from 1.2x to 1.02-1.09x at
  2 slots, and Inkling-2's drafters lose to drafting off on prose at 2.  Dropping it may also free the drafter's scratch.
- [ ] [perf][prefill][qwen27] Re-measure `BASALT_DENSE_PROMPT16_ROWS` (2500): chunks under it stay on MMQ, a crossover
  measured with 8 MiB conversion slices.  With 64 MiB it is probably lower, which would reach short and mid prompts.
- [ ] [perf][prefill][glimmer] The GPU idles about 4 s of a 19 s read (CLI 16.5k tokens, 2026-12-28; the unprofiled
  time matches, so it is not the profiler): 2.5 s between the attention's chunk launches (`attn_flash` / `attn_merge`,
  67k gaps of ~37 us) and 0.9 s between converting a slice and multiplying it.  Try larger key chunks for prompt
  windows first.
- [ ] [correctness][prefill][glimmer] a Q4_K prompt's logits depend on the window width (128 against 1024 rows: up to
  0.04 in logprob, same first token, 2026-12-28).  Find whether the MMQ product or the attention sums by width; a cached
  prefix splits a prompt into other windows, so cold and cached replies may differ too (not checked).
- [ ] [perf][mistral5][glimmer][inkling2] Small, output unchanged: the LDS bank-conflict remap that helped Qwen4 and
  qwen3.6-27B (52619bd48) was left out of three attention kernels: mistral5 `sdsa_attend_wmma.cuh` (under 2% of its
  prefill), Glimmer `attn_flash_kernel` (-6% of the kernel, ~1% of decode), Inkling-2 `attn_prompt_wmma_kernel` (-3% of
  the kernel, ~0.3% of prefill).  See DONE 2026-12-25.
- [ ] [perf][dsv4] Small, output unchanged, gain not measured: `dspark_moe` / ds41 attention on HIP use the compat
  cp.async helpers (synchronous loads: they work).  Give them native vector loads.  The drafter is a small share of a
  round (2026-12-21 profile).
- [ ] [perf][inkling2] at `max-running 2` both drafters lose to drafting off on prose (total tok/s: DFlash2 94, DSpark
  88, off 118; 2026-12-25, `bench.py -j 2`), while code gains (136 / 131 / 115).  A drafting threshold or shorter window
  for low acceptance might keep both.
- [ ] [perf][prefill] Small, output unchanged: unpack Q3_K / Q6_K weights with `vsub4_nosat` (dp4a.hpp) in the MMQ
  prefill tile loads too, as the decode kernels do: 1-4% on the kernel, under 1% served (DONE 2026-12-24).
- [ ] [perf][mtp][mistral5] Tree drafting (Carnelian v2026.12.14: multi-branch draft trees, `T <= 8`, from the MTP top-8
  logits).  Low expected gain by their own README: IQ3_XXS 115.5 -> 180.6 tok/s with the linear chain, 116.9 -> 184.4
  with trees (~2%), nothing on IQ3_S.  The larger lead may be the drafted round's cost: ~2.1 tokens a round here for a
  1.2x gain, against their ~2.25 for 1.56x, so a round costs ~1.7 plain tokens' time against ~1.45 (other card, quant
  and prompts: rough).
- [ ] [perf][prefill][mistral5] Copy the next layer's experts ahead by a routing guess, as qwen4exp does
  (`prefill/ahead.cpp`: uses the link while it would idle; only for chunks below `stream_all_min()`).  Measure first how
  long the PCIe link idles in a NemoChonk prompt read (2026-12-26).
- [ ] [perf][decode][mistral5][inkling2] A MoE tail planned on the GPU, as qwen4exp has (no host round trip for the
  routing): check which other engines wait on the host there and for how long.  qwen4exp's gives up PCIe expert reads
  (first item above), so keep those (2026-12-26, not measured).
- [ ] [perf][decode][prefill] Kernel fusions like qwen4exp's (gated residual, GDN, attention) in the other engines: the
  kernels fit that architecture and do not carry over, so look for launch chains in each engine's own trace.  Its MoE
  gate/up fusion was judged under 1% (DONE 2026-12-24) (2026-12-26).
- [ ] Glimmer Q4_K: upstream's inline-picture prefill chunks (`PrefillImageSpan`) are not handled by `body_q4k`.
- [ ] `dequant_bf16_test`: confirm the HIP compile.  The functions it used moved to `tests/kernels/dequant_forms` (upstream
      e4e559627); on CUDA it builds and passes on the UD-IQ4_XS shards (4 types, 2026-12-28).
- [ ] [correctness][inkling2] the long prompt (4k tokens) gets different greedy logits at `max-running 2` than at 1 (up to
  0.67 in logprob at token 1, different reply), one request at a time or two at once, drafting or not (2026-12-25).
  Short prompts match.  Not looked into.
- [ ] [perf][prefill][qwen27] 16-bit prompt products below 2500 rows: they would need the weights converted inside the
  GEMM's tile loads (a chunk now converts all of them).  See [plan-dense-gemm16.md](plan-dense-gemm16.md) (2026-12-26).
- [ ] [perf][prefill][swift][serve] Flash-Next: the short-read path was slower than the prompt path it replaces.
  Fresh prompts sent straight to the engine (2026-12-26, IQ3_XXS thin pack, 7900 XT, two reads each): with drafting on,
  64 tokens (`--short-read 64`, decode windows) 0.52-0.58 s against 0.32-0.37 s for 66 tokens (prompt path); 32 tokens
  0.35-0.42 s.  With drafting off, 32 tokens 0.9 s and 64 tokens 1.2-1.6 s.  Not checked: real follow-up turns on a
  cached conversation, which may differ.  Time those with `--short-read 0` against the default (the two paths compute
  differently, so compare replies too).  Also open: any read takes at least ~0.3 s, and how much of that is converting
  the ~4 G of dense weights per chunk is not separated.  Harness: `~/tmp/llama-ab/basalt-q27g16/qfn/`.
- [ ] [bug][prefill] CUDA: `prefill_native_bf16_test` fails at once with `cublasLtMatmul: cuBLAS status 15` (RTX 5060 Ti,
      CUDA 13.0, 2026-12-28), here and on plain upstream f38916900.  So `native_bf16` is not checked.  Not looked into.
- [ ] [deferred][perf][prefill] `mul_mat_q` (src/prefill/mmq): dense 5120x2816x4096 is ~50 TOPS against ~92 raw int8 WMMA and
  ~78 with a scale epilogue; weight-tile loads ~0.4-0.5 of ~2.5 ms.  It is 69% of qwen27's prefill kernel time and 44% of
  inkling2's.  Tools: `~/tmp/llama-ab/basalt-mmq/`
- [ ] [deferred][feat][qwen4] `gdn_window` `rec_tree32`, `dec_gdnf` fused recurrences and the qsa cluster top-k
  (`query_active_clusters` -> `kUnsupported`): no RDNA3 form (checked 2026-12-25: they need thread-block clusters / DSMEM,
  and `dec_gdnf` also needs `dense_tc`'s wgmma).  The unfused and non-cluster paths run.
  (`mmqbench.cpp TYPE W K T [EXPERTS] [REPS] [--hash]`, `mk.sh`, `sweep.sh`, `ab.sh`).
- [ ] [deferred][dense][perf][qwen27] qwen35 dense speed.  Prefill kernel time (16.7k tokens): `mul_mat_q` 68.8% (item above),
  prompt attention 9.9%, mmvq 4.8%, gdn_chunk 2.6%: nothing but MMQ can give 5%.  Decode attention is latency bound (~15 us a
  32-cell chunk; prefetching the next chunk was slower).  
- [ ] [deferred][dense][perf][inkling2] prefill (~2100 tok/s, 15.8k tokens, kernel time): `mul_mat_q` 43.9%, Q8 GEMM 10.9%,
  attention 10.2%, `ctrl_down_prompt_kernel` 5.3% (emulated tf32 MMA: a WMMA rewrite cannot reach +5% overall), projections
  4.2%.  Decode: `native_q8p_chain_gemv` ~3.8 ms a token, and 16-byte loads in the same chain order gave no speed.  
- [ ] [deferred][feat][mtp][qwen4] build the pack's MTP section from Strata's `mtp-Qwen4-35B-A3B-Q4_0.gguf` (on S980; blk.40 with
  llama.cpp names). 
- [ ] [perf][qwen4] examine the qwen4-specific code for any optimized structures/paths like the now-shared Gemm prefill which should be moved to a common area and utilized on more models

## Deferred (parked on purpose)

- [ ] [deferred][perf][prefill][kv][qwen4] `--kv nvfp4` reads prompts ~40% slower than int8 (code-25k 2440 vs 4150 tok/s,
  2026-12-25): `split_d_nvfp4_kernel` / `prompt_attn_warp_kernel<2, true>` are the emulated MMA.  Why not now: nvfp4 is
  also the least accurate format measured (DONE, "K/V formats"), so it is only for a context that does not fit in int8.
  It needs an NVFP4 decode stage in the union WMMA kernel plus the FWHT rotation of q and its inverse on the output.
  (The disabled `qsa_prompt_union_parity` still faults in the ungated `split_d_nvfp4_kernel`; the gated one, which the
  engine runs, is fine.)
- [ ] [deferred][perf][prefill][kv][qwen4] `--kv fp16` reads prompts at ~0.72x int8: its union kernel is not ported
  (warp-pair barriers are PTX only), so the FP32 decode chunk kernel reads them.  Why not now: int8 is the format to use.
- [ ] [deferred][feat][mistral5] `--gpu-mode tensor` two-card TP2 (`plan_tp2`, `gdp_scan_tc`, `prefill_tp2_ops`, `tp_ops`,
  `tp_ar_wire`): refused with an error on HIP (`model.cpp`), and every `asm` there is `BASALT_HIP_BODY_UNPORTED`.  Why not
  now: this box has one card to run it on.
- [ ] [deferred][correctness][mistral5] three NVIDIA-frozen hash checks skipped on HIP in `mistral5_kernels_parity` (the
      second `stream_step` read `a1` and its q8_1 codes, and the taps==4 hashes of `gdp_conv` / `gdp_prep`); their FP64 and
      GPU-vs-GPU checks hold, no user-visible effect.  Compile flags do not reproduce them (`-ffp-contract=off` fails 8
      checks, `=on` breaks `gdp_gate_norm` / `gdp_scan_prompt`).  The taps==4 paths call `expf` (and `gdp_prep` a
      `1/sqrtf`), which nvcc's fast math builds on NVIDIA's approximation units, so I think no AMD contraction setting can
      give those bits (not verified on CUDA hardware); why `a1` differs is not known.
- [ ] [deferred][mxfp8][mistral5] the MXFP8 paths: `prefill::mxfp8` slow (~1 TOP/s, `kNS = 1`, measured before
      c7f946a39, not re-measured), `mx8_dense` stubbed (fp16 WMMA over MXFP8 blocks would be the port), `native_mxfp8_full32`
      and `mx_mmvq_cpasync*` decline.  Deferred 2026-12-24: no MXFP8 / NVFP4-weight pack that runs on this card is on disk
      (NemoChonk is a thin GGUF K-quant pack; qwen4 / inkling2 / deepseek packs are GGUF quants), so none of it can be
      measured served.  `prefill::mxfp8` is used by gemma4, inkling2's MXFP8 packs and qwen4exp's MXFP8 experts.
- [ ] [perf][decode][dsv4] Decode CPU experts (~28% of the 2026-12-21 window is the GPU waiting): no lever left without a trade the user picks.
  The VRAM tier cannot grow (peak 19.4-19.9 of 20.0 GiB, with the display on the card); a smaller `max-context` would free ~1.5 GiB of KV at most
  in proportion.  The pool picks 13 workers itself (13: 19-20 ms/GB, 19: 25-31) and does ~55 GB/s of the 75-79 a raw read gets; what the workers do
  with the rest needs `perf`.
- [ ] [perf][decode][dsv4][exl3] **NEEDS USER (download)**: would EXL3 be a free win (decode cost absorbed by idle GPU time)?  There is no DeepSeek EXL3
  source on this machine (2026-12-24: models folders and the download log; the only EXL3 4.17 there is Qwen4), so it cannot be tried.  Also, basalt has no EXL3 pack path for deepseek41 (upstream issue 2697, closed as not planned); STQ is its only
  trellis option there (1.75bpw: 122 GiB loaded), never run on HIP.  Public EXL3 quants exist (turboderp 1.68 and 2.25bpw), which Maya runs.
  Disk is short for any of them (2026-12-24: 37 GB free on home, 11 GB on S980).
- [ ] [perf][dsv4] **NEEDS USER (`perf`)**: per-function CPU profile (are the CPU expert workers spinning or computing?).  `perf` is not installed and
  this box cannot `dnf install`; a brew or container perf needs your go-ahead.
- [ ] [deferred][perf][kv][qwen4][nas] `--max-context` costs decode speed even with `--kv-resident` (found 2026-12-16, MTP pack, `--spec 3`, sampled, 3 seeds): code on the NAS 5060 Ti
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
  Deferred 2026-12-24: not worth it on the re-measured numbers above.
- [ ] [deferred][perf][prefill][glimmer] **TODO: fp16 prompt GEMM.** The prompt GEMM (`native_q4k_mmq_kernel`) is 89% of prefill at ~34 TOPS; its per-sub-block scale/min epilogue is about a third of its time (53 TOPS with it stubbed out). Idea: dequantize the Q4_K weights to fp16 in the LDS staging (q * sc is at most 945, exact in fp16; fold dm.x / dm.y) and run plain fp16 WMMA against fp16 activations with fp32 accumulation: no epilogue, no activation quantize pass, more precise activations; est. +15-25% (dequant costs 15-20%). Risks: prefill numerics differ from decode's int8 dp4a math (KV cache rounding), a new kernel plus an activation conversion pass; re-check KLD and the long-context identity tests (`glim_code.sh`-style) after. Other GEMM ideas: 128x64 tiles / 8 waves (211 VGPRs + scratch today).  Superseded while MMQ is on (see the Glimmer item under Features).
  Deferred 2026-12-24: MMQ is the default for Glimmer prompt windows (`BASALT_GLIMMER_MMQ=0` turns it off) and the LDS-tiled
  path this would rewrite only runs without it.
- [ ] [deferred][feat][fmt][qwen4] Never measured on this card: IQ2_XS, IQ1_M, Q2_K, Q3_K, Q4_0, Q5_0, Q5_1 experts
  (no local Qwen4-35B-A3B GGUF with them; basalt has `Fmt<>` for all).  If one turns up: convert with `--sections-from
  <IQ3 -mtp pack> --compat-bf16`, run the served A/B, check the tail list (`DM_PAIRS`) covers its gate/up+down pair.
  Deferred 2026-12-24: no weights to measure (IQ2_XXS / IQ2_S / IQ4_NL are measured, see DONE).
- [ ] [deferred][feat][fmt][qwen4] IQ3_XXS's own tail is also formats-off (down IQ3_S/21 is not in DM_D_FMTS) but silent: every expert is resident there, so it does not matter.
  Deferred 2026-12-24: still so (`DM_D_FMTS` has no 21).  It only picks the path for experts outside VRAM, never the output;
  revisit if an IQ3_XXS setup stops fitting every expert.
- [ ] [deferred][feat] `vmm::alloc_host` all-devices form is a stub on HIP.
  Deferred 2026-12-24: HIP has no host VMM (`alloc_host` returns nullptr in every form); both callers (`ram_load.cpp`,
  `expert_tier_direct.cpp`) fall back to registration / `cudaHostAlloc`.
- [ ] [deferred][perf][prefill][glimmer] chunked prompt eval for Q4_K (NVFP4's layer-major 2048-row path).  Parked
  2026-12-24: the Q4_K prompt read is 77% MMQ with the GPU 94% busy, and 256-row windows instead of 128 measured only
  +3.4% (637 vs 616 tok/s, cold code-25k), so a 2048-row path is worth at most ~7% and needs `attn_prompt` on HIP, Q4_K
  products and the drafter commit in `PromptPath`, and ~400 MB of chunk buffers.  256 rows alone is not worth its VRAM
  (2026-12-22: no longer fits max-context 180000); 512 fails the load probe (q8_1 quantize takes 320 columns).
  2026-12-26: the ~7% was too low (the saving per row only appears from ~1024 rows): 2048-row chunks estimate +25% on
  MMQ, +35-40% with 16-bit products where faster, and fit at max-context 50000.  See
  [plan-shared-prefill-gemm.md](plan-shared-prefill-gemm.md) step 4.
- [ ] [correctness][glimmer] greedy chat replies differ between `spec 12` and `spec 0` from the first token (up to 0.17
  in logprob; same at a4e264be1, so older than the IQ work).  With `BASALT_Q4K_WMMA=0` only one prompt's first-token
  logprob still differs (0.013, same text): mostly the Q4_K window WMMA kernel, which is not bit-identical to the
  one-column kernel (glimmer-q4k-plan.md), plus something smaller.  Raw `/v1/completions` texts matched.
- [ ] [deferred][feat][glimmer] vision with `gpu-mode split` is untested (one card here).
- [ ] [deferred][perf][glimmer] flash attention for batched segments (`max-running` > 1 drafting windows, `kv.at.n > 0`):
  they still take `attn_mma_kernel`.  Tree windows moved 2026-12-24 (DONE); the Glimmer config here runs one request.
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

- [note][qwen4] bit-level compare against CUDA is not possible (different kernels); per-layer residual dumps would localize sub-noise bugs.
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
