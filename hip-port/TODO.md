# HIP / RDNA3 port - todo

Profile basis: 2048-token prefill of Qwen4-35B-A3B-IQ3_XXS, `--spec 2 --prefill 512 --kv int8`, `rocprofv3 --kernel-trace --stats`
(now ~927 ms GPU, ~1885 tok/s; was 5.3 s / 360 tok/s).  Rule of thumb agreed: do everything worth 5%+ of prefill, then decode.

## Startup

- [ ] qwen4 iq3 reports this warning on boot:
    [server] warning: mid_chain: device not covered (42 SMs, 65536 B optin smem; need 16, 101376): the unfused kernels run
    [server] warning: mid_chain: device not covered (42 SMs, 65536 B optin smem; need 16, 101376): the unfused kernels run
- [ ] qwen4 iq3 reports this warning on boot:
    [server] warning: fallback: dense_tc projection on native_mmvq (types 2 / 14)
    [server] warning: fallback: dense_tc projection on native_mmvq (types 32 / 8)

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
- [ ] ~~4 bf16 products still go to hipBLASLt (K or pointer alignment misses `gemm16_fits`).~~  Does not reproduce on the CLI
  FN w16671 path (2026-12-17): 1502 GT trace calls == 1502 gemm16 launches, zero blas-ish kernels in the profile.  If it is
  still true anywhere it is the decode-window path or older binaries - re-verify there before spending on it.
- [ ] kv=fp8 fails to load swift (int8 works): [server] error: Swift-Flash-Next-IQ3_XXS did not load: qsa_dec_attn: shared-memory opt-in failed: invalid argument; SIGABRT in idle
- [ ] crash after running code-25k and then p50 back to back on swift: 
      [server] error: engine reported mtp: swapping the K/V failed
      [server] s1 done  pp=26277/0c  tg=0  end=error
      12-17 00:51:38 basalt serve: warning: conversation cache: restoring a parked conversation failed (mtp: swapping the K/V failed); reading the prompt from the start
      12-17 00:51:38 basalt serve: error: mtp: swapping the K/V failed
      12-17 00:51:40 basalt crash: error: SIGSEGV at 0x1 in idle
- [ ] crash after running prose x5 and code-25k x5 on qwen4-iq3:
      [server] error: engine reported mtp: spilling the working K/V failed
      [server] s1 done  pp=55/0c  tg=0  end=error
      12-18 17:27:26 basalt serve: error: mtp: spilling the working K/V failed
      12-18 17:27:26 basalt crash: error: SIGSEGV at 0x1 in idle
- [ ] warning encounted while running swift iq3 qfn after 5x code and then starting to prefill code-25k
      12-18 17:35:21 basalt: warning: qsa_prompt_attn_union declined (24 query heads over 2 KV heads, the kernel is built for 8 per KV head): slower path runs

- [ ] the engine's `--serve` mode aborts on the first prompt read with speculation on, dflash2 packs:
      `tools/greedy_identity.py` (its BASE is `--spec 7`) - both Qwen4-35B-A3B-IQ3_XXS-mtp-dflash2 and
      Swift-Qwen3.8-Flash-Next-IQ3_XXS-mtp-dflash2: "warning: a CUDA error was pending before slot 0's read:
      invalid argument" then "error: dequant launch: invalid argument" (dequant_bf16.cu - likely a pending async
      error surfacing at the next sync check).  `--spec 0` runs (bisected 2026-12-17).  Not prompt size (400-token
      and 8189-token fixtures both crash), not max-context (8192 and 32768 both crash), not QSA prompt attention
      (reproduces with BASALT_QSA_NATIVE=0, and Q4's union path accepts before attention runs).  The CLI generate
      mode DOES run the same packs with the default spec (8-round windows) - so the trigger is the serve-mode +
      spec interaction, or spec 7 itself.  Suspect: the DFlash-2 drafter's AMD path (3-stage BF16 window gemm,
      commit e207ed04a); dequant_bf16 is that family.  Found while testing the native prompt-attention kernel (W);
      W's code is not on the crashing path.
      UPDATE: likely ONE bug, two surfacing points.  With --spec 0 the same engine latches "invalid argument"
      during the serve-only warmup reads ("prompt path warmed by two internal prompts of 8190 and 4353 tokens",
      sized off --max-context) - reproduced on the A/B's native-off ref side (pre-W kernel sequence), on FN only
      (Q4's identical warmup did not latch); VRAM is tight there (a 3.39 GiB buffer ask with 0.90 GiB free).  The
      spec-7 run latched the same error and surfaced it at dequant's check; spec 0 limped until the window-end
      drain reported it ("verify: an error latched at the window's end").  The user's serve configs (ctx 200000,
      kv-resident) don't hit it.
- [ ] serve shutdown SIGSEGV: `basalt serve --config` on both packs (W build, 2026-12-17) - request completes
      cleanly (end=stop / end=length, DRAFTS line printed), then on the server's stop the engine dies with
      "basalt crash: error: SIGSEGV at 0x1 in idle" before "[server] stopped".  Same signature as the 00:51
      code-25k/p50 crash above (that one had a K/V-swap failure first) AND the user's 12-16 23:36 run
      (cache dir 940fc712322ce9b4) - so it predates this session's changes.  A teardown race?  W's kernels are
      not on the shutdown path.
- [ ] draft_tally prints "DRAFTS 0 0 0 0 -" on MTP-drafter runs that accepted drafts: the FN serve request logged
      "drafts accepted 16 of 21" (and the Q4 one 20 of 41) yet the DRAFTS line shows 0 rounds - the tally's
      add() sits in the spec-window loop and the MTP acceptance path does not go through it (or vice versa).
      Observation-only bug; the DONE line's own accepted/offered figures are right.

## Decode

- [ ] intermittent CLI decode crash (2026-12-17, J sweep): fn-w4096 at J=96 died with "basalt: error: verify:
      timed out at layer 26; device plan: ring 26 published (entries: VRAM 15, peer 0, CPU 65), host flag 26;
      its GPU waits were released and the GPU finished" (exit 1) after prefill completed (2418.8 ms).  A rerun
      of the same cell was clean (no recurrence), and mul_mat_q is prefill-only, so this is unrelated to the J
      knob - a device-plan ring timeout under the CLI's spec-8 windows.  Distinct from the serve warmup's
      invalid-argument latch and the shutdown SIGSEGV above.
- NOTE (2026-12-16): the "91.9 tok/s" decode figures below came from prompt p_c, where the prompt-lookup (suffix) drafter happened to hit; that prompt
  swings 76.6 greedy / 90.8 sampled with it on.  Real plain decode on the 7900 XT (code/prose prompts, drafting off) is ~78 tok/s greedy AND sampled
  (temp 0.5 / 1.0, top-k 20 or off: 75-79) - there is no sampler slowdown.  Strata's no-spec is 94 (code) / 88 (prose), so plain decode is ~17-20%
  behind; with MTP spec 3 basalt is already at par (142 vs 146-148 code, 108 vs 109.5 prose).  Profile decode on the code/prose prompts, not p_c.
- Plain decode profile (code prompt, drafting off, rocprofv3, 2026-12-16): ONE token = 1090 kernels (~27 a layer), 14.4 ms wall under the profiler.  Idle
  gaps between kernels: 84k gaps of 2-5 us (avg 3.6 us, ~660 a token = ~2.4 ms/token, 16% of the decode region), kernel union busy 77%.  CAUTION: rocprofv3 inflates these - the profiled run was 15.2 ms/token against 12.7 ms
  unprofiled, i.e. ~2.5 ms of profiler cost, about the size of the measured gaps - so the real launch gap is at most ~1.6 ms (12.7 wall - 11.1 busy) and
  probably less.  Kernel busy time (~11.1 ms/token) is the bigger target: reaching Strata's 94 tok/s (10.6 ms/token) needs kernel efficiency, not just fewer launches.  Per token: native_small_q80 150 x 15.8 us (16%,
  ~35% of bandwidth), hc8_down+hc8_up 81+81 x ~12 us (13%), Q6K mmvq_multi 61 x 30 us (13%), native_quantize_q8_1 111 x 2.7 us (fuse into the producers),
  bf16 mmvf pair/multi 40 x 24 us, MoE gu/down multi, route_plan_few 40 x 11 us, gdn_commit_* 3 x ~200 us per token (the commit kernels, ~5%).
- [x] hc8_down (AMD form) ran the four streams one after another in one 256-thread block; now one 1024-thread block, a 256-thread group a stream
  (bit-identical row hashes): 13.5 -> 10.5 us, plain decode 78.6 -> 80.2 tok/s.  Still latency bound (bandwidth floor ~3 us).
- Strata comparison (2026-12-16, same model, no-spec, rocprofv3 kernel trace of a 150-token window; Strata 9.38 ms/token busy, 1172 launches/token, 94 tok/s
  unprofiled; basalt 1090 launches).  Strata's profile: `~/tmp/llama-ab/qwen4-nospec-1216/` (made with `bash ~/tmp/llama-ab/prof-strata.sh TAG CFG`; the
  config's `exe` must be the rocprof wrapper `~/tmp/llama-ab/qwen4-prof-tools/rocprof-engine.sh`, which reads STRATA_PROF_OUT - a plain server run under
  rocprofv3 never writes the engine's trace).  ms/token basalt vs Strata (basalt's sum overcounts a little, its second stream overlaps):
  MoE experts gu/down 2.52 vs 1.38 (+1.14; basalt native_down_multi ~28 us vs Strata native_down_lds ~14 us, gu 26-31 vs ~20), bf16 matvec 1.11 vs 0.44
  (+0.67), hyper-connection 2.17 vs 1.62 (+0.55; Strata gr_down_q8_fast is 7.2 us vs our hc8_down ~10.5), Q8_0 dense 1.88 vs 1.45 (+0.43; Strata runs a
  PACKED layout - STRATA_Q8_PACKED, 18.9 us big / 3.6-5 us small kernels - the 34-byte Q80Block cannot take 16-byte loads), GDN 1.00 vs 0.72 (+0.28),
  Q6K 2.01 vs 1.77 (+0.25; Strata's rdna_q6k is also ~29 us a launch, so Q6K is NOT the gap), attention equal, routing -0.18.  Order: MoE gu/down, bf16
  mmvf, hc8_down, Q8_0 packed layout.
- [x] MoE down for 16-call rows (IQ3_S / IQ4_XS at n_ff 512): `native_down_sub16_kernel` (iq_kernels_down.cuh, AMD-only dispatch in launch_down): the 32-lane
  generic path left lanes 16..31 idle; now 16 lanes a row, 2 rows a warp, 64 rows a block, the group's activations in LDS.  Bit-identical row hashes;
  down<21> 33 -> 20 us, down<23> 25 -> 21.5 us; plain decode 80.2 -> 82.8 tok/s.  Strata's native_down_lds is ~14.5 us: the rest is its staged
  codebook (Split<21>::load<STAGE_GRID> takes the grid + sign masks from LDS: `(g ^ m) + (m & 0x01010101)`; basalt's Split<21> ignores STAGE_GRID).
- [x] shim `__vcmpne4` / `__vcmpeq4` / `__vsub4` as SWAR (exact: 524M random pairs checked on the GPU, row hashes identical): NO decode gain (82.6-83.5 either
  way), kept because it is exact and cheaper.  Like `__vsubss4`: these kernels are bound by memory access / structure, not byte-SIMD ALU.
- Result of today's decode work (hc8_down + sub16 down), 3 seeds sampled temp 1.0 top-p 0.95 top-k 20, 600 tokens: plain 77.7 -> 83.1 code / 78.6 -> 83.7 prose;
  MTP spec 3: code 142.1 -> 152.0 tok/s (accepted 0.80, 2.39 tokens/round), prose 108.0 -> 113.5 (Strata: 146-148 / 109.5).
- [x] MoE gate/up structure experiments (2026-12-16), all NEGATIVE: gate/up stays ~32 us a launch (IQ3_XXS; Strata's ~20) whatever the row mapping.
  (1) `native_gu_rows2_kernel` (two rows a warp, existing, `--exp gu_rows2=1`) extended to IQ3_XXS/IQ3_S/IQ4_XS: bit-identical, 5 interleaved pairs 81.7 vs 80.1 tok/s (noise / slightly worse).
  (2) `g_gu_stage` (native_gu_multi_sx_kernel, activations in LDS): bit-identical, ~77 vs 82 tok/s.
  (3) 16-lane sub-warp per gate+up pair (4 calls a lane, calls (t, t+32) and (t+16, t+48) paired so the bits equal the 32-lane butterfly's): bit-identical,
  `<18>` 32.2 us (same), `<21>` 34.7 (worse), `<23>` IQ4_XS 56 us (much worse: the table-lookup decode of 8 loads in flight).
  So the gap is not MLP, activation reads or reduction shuffles.  Still untested: Strata's fused SwiGLU + q8_1 epilogue (saves the gate/up round trip and
  the 2 us swiglu launch, ~0.5%), fewer/fatter blocks (Strata: 64 rows a block, ours 8: 1024 blocks a launch, each re-staging the grid), and whether Strata's
  20 us was measured on the same expert mix (re-profile its gu kernels per format before more work).
- [x] long context (code-25k, 26180-token tool-use prompt, bench/bench.py via `basalt serve`, temp 1.0 / top-p 0.95 / top-k 20, 600 tokens, 3-4 runs, 7900 XT,
  max-context 131072, kv int8, kv-resident 32768).  FIRST it crashed: `split_d_kernel` (qsa_prompt_union_split_d.cuh, the union-attention fallback for a tile whose
  union passed the cap; reached from ~13k tokens of prompt) used `bar.sync N, 64` named barriers = `__builtin_trap()` on AMD (HSA exception 0x1016 at chunk 13312).
  Fixed: `pair_sync` is `__syncthreads()` on AMD (every thread runs the same stage loop, bound `end`).  CHECKED (2026-12-16): an 11245-token prompt (code-25k's text), prefill 2048,
  `BASALT_QSA_UNION_CAP=1` (every tile through split-D) vs the default cap (union kernel): top-5 logits of the three comparable positions differ by 0.06 / 0.08 / 0.16 mean
  (worst 0.35 on a near-tie), the size of the AMD-vs-CUDA noise floor (~0.14); the split-D run is bit-identical across 3 repeats (no barrier race).  Not compared with CUDA
  directly.
  Results: basalt MTP spec 3 148.5 tok/s median (142.4-153.5, accepted 0.77-0.85); basalt spec 0 (MTP pack, drafter unused) ~99.7 steady (the first two
  runs 62 / 82 were warm-up of the expert adaptation); prompt eval 3000-3400 tok/s (first, uncached run).  Strata, same prompt and card, the user's terminal config
  (STRATA_ATTN_PRE75=1, _SLOTS=1, ATTN_LANECELL=0): spec 3 137.2 (126.8-138.3, accepted 0.81, avg depth 1.7), spec off 92.7; same with PRE75=0/SLOTS=0: 128.7
  (101.8-132.8) = the PRE75 attention kernel is worth ~6% there.  So at 26k basalt is AHEAD of Strata (MTP +8%, plain +7%) while on the short prompts plain is
  behind (83 vs 94): different expert routing per prompt, so do not read the two as one trend.  NOTE: the plain pack (no drafter) was gone from
  /mnt/S980-A/export/models when this was run (only the -mtp pack remains); bench_mtp.py's "off" rows need it.
- [!] CORRECTION (2026-12-16, late): the "plain decode ~83 tok/s" baseline used all day came from the CLI (`--spec 2 --suffix-draft 0`), which runs every token as a
  2-row verify window; the user's rule is to measure through `basalt serve`, so ignore CLI plain numbers.  Served with `"spec": 0` on the PLAIN pack
  (bench/bench.py, 5 runs after one discarded warm-up, temp 1.0 / top-p 0.95 / top-k 20, 600 tokens): code 101.2 tok/s (100.9-101.7), prose 100.5 (99.3-100.7),
  very stable.  Strata no-spec, same card: 94 code / 88 prose.  So basalt plain decode is AHEAD of Strata (+7% code, +14% prose), and the per-kernel gaps (MoE gate/up,
  bf16, hc8, Q8_0) are not showing in the end-to-end number.  The MTP pack with spec 0 (drafter loaded, unused) is slower and noisy: code ~100 but prose 68-100;
  its cost (drafter memory / expert cache?) is a todo.  bench_mtp.py "off" rows serve the plain pack (`--off-pack`).  The kernel changes of today stand (bit-identical).
- [x] SERVED plain decode profile (2026-12-16; plain pack, spec 0, rocprofv3 on the engine via a wrapper passed as `python -m serve.server --engine-bin WRAP --config ...`, then SIGINT the
  server so the trace flushes; 1200 decode tokens): 1120 launches / 10.5 ms of kernel time a token (profiled; 84 tok/s profiled vs 101 unprofiled).  By duration: <4 us 399
  launches 0.84 ms, 4-10 us 307 launches 2.1 ms, 10-30 us 336 launches 4.3 ms, >=30 us 78 launches 3.3 ms.  Top kernels: native_q6_k_mmvq 1.93 ms (61/token; the 8192-row
  launches 27 us ~60% of bandwidth, LM head 664 us ~78%), native_small_q80 1.67 ms (150/token), hc8_up 0.85, hc8_down 0.63, gu<18> 0.45 + gu<21>/<23> 0.32, bf16 mmvf 0.73,
  down 0.55, verify_attn 0.32, route_plan1 0.23.  Steady 60 ms window: kernels merge to 72% busy (28% idle, part of it profiler gaps), 6.3 ms of 49.5 ms summed kernel time is
  overlap between queues.  The "tail" kernels (gdn_commit_layers_dyn 204 us, gdn_commit_finish 198 us) are ~100% overlapped by main-stream work (their own queue): FREE.  The one
  real tail cost is `wait_flag_ge_kernel` ~225 us/token, ~196 us of it not overlapped = the GPU spinning on the host flag between tokens (logits -> CPU sampler -> next token):
  ~2%.  Candidates: GPU-side sampling (remove the round trip), fusing the ~150 quantize_q8_1 launches a token (~0.3 ms + their gaps), small_q80, route_plan/combine/sigmoid_scale.
  Q6_K with 2 / 4 rows a block: bit-identical, 98.9-99.4 vs 100.5-100.7 tok/s (no gain, reverted).
  The per-token flag wait is NOT sampling (basalt samples on the GPU: sampler_greedy/sort/split/wide + Philox; the sort sampler was ported to AMD in 763b942d7) and NOT the n-gram (PLE)
  rows: served A/B (6 runs each, interleaved twice) `ple-io ram` 101.2 vs `direct` 101.1 tok/s, `exp: "ple_dev=1"` (device gather; the served config accepts `"exp"`) 101.5 / 101.3 vs 101.0 / 101.1 =
  noise.  One wait a token, not one per MoE layer, so not the CPU expert pool; probably the inter-graph hand-off (record_inputs.cpp:93, `m_flag_ + 12`).  ~2%, left alone.
- [x] quantize_q8_1 fusion into hc8_up (2026-12-16), no gain on the 7900 XT, KEPT behind `--exp hc8_q8=1` (served config: `"exp": "hc8_q8=1"`; default off; AMD only, `hc8_gr_q8_ok`; try it on other cards): hc8_up with 32 columns / 1024 threads a CTA so a whole q8_1 block of `mixed` is in one CTA (smem transpose, one warp a
  token quantizes), flag `FusedGrArgs.xq`, `hc8_gr_q8_ok()`, recorder skips the quantize after the half-0 read (40 of the ~112 quantize launches a token).  Bit-identical (row hashes),
  but served plain decode 100.6-100.8 code / 100.0-100.8 prose vs 101.2 / 100.5 before: hc8_up got ~1.3 us slower (15.4 vs 14.1 in 2-token windows), which cancels the 1.6 us launch.
  Lesson: removing a launch is worth ~its kernel time on the GPU (~1.5 us), NOT an extra 2-3 us of "gap"; fusing the other tiny kernels (route_plan 5.7 us, combine 2.4, sigmoid_scale 3.3,
  quantize 1.4-2.1) can pay at most ~their own time, ~1-2% in total, so it is not worth the plumbing unless the fused kernel is also faster.
  Useful side result: on AMD, `q8_1_fm.cuh`'s `fm_div` is a plain IEEE division, which differs from native_quantize_q8_1 (built with -ffast-math) in 8 of 524,288 random blocks; the bits of
  the fast-math build are `d = amax * (1/127)`, `q = round(xi * __builtin_amdgcn_rcpf(d))` (0 differences over 16.7M values, test in the 2026-12-16 session scratchpad q8t/).  Anyone using
  q8_1_store_fm on AMD to match native_quantize (gemma4 glue, deepseek41, qwen4exp qsa_dec_attn) gets 1-in-65k-block mismatches.
- [ ] MoE gate/up (still ~32 us a launch, Strata's fused ~20 us): port Strata's `native_gu_fused_kernel` (EXP_MODE 8 on gfx11: gate/up + SwiGLU + q8_1
  requantization in ONE launch, the group's activations and codebook grid in LDS; iq_kernels.cu in Strata/engine/src/kernels/cuda, comment "dflash2-kern")
  and stage the IQ3_S / IQ3_XXS codebooks for the down kernel too.  That also removes 2 of the 4 small launches around each MoE layer.
- [ ] other Strata deltas (ms/token): bf16 matvec +0.67 (basalt bf16_f32_mmvf_pair 16-24 us vs Strata's 4 us class), hc8 +0.5, Q8_0 dense +0.4 (packed layout), GDN +0.3.
- [ ] next: fuse the 111 quantize_q8_1 launches into their producers, fewer/larger small_q80 launches, look at what Strata's decode launches per token
  (profile its engine under rocprofv3) for the kernel count to aim for.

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

- [x] Other quants (2026-12-16): UD-IQ4_XS (IQ4_XS gate/up, Q4_K down) and Heretic Q5_K_M (Q5_K gate/up, Q6_K or Q5_K down) packs, `configs/`. Both logged "device-planned MoE tail is off: an expert format the kernels do not cover" (host-planned path: ~480 more launches/token, ~2 ms/token more idle than IQ3 in rocprof). Fix: Q4_K (12) added to DM_D_FMTS, pairs (23,12) and (13,13) to DM_PAIRS (dec_moe_experts.cuh); the warning is gone. UNCOMMITTED. IQ4_XS: row hashes identical, served speed unchanged (spec 3 ~145-150 either way). Heretic: served +8-9% at spec 0 (~87 -> ~96), +12-20% at spec 3 (~134 -> ~154), BUT its logits change (mean |dlogit| 0.24, max 1.7 over the top-5 of 41 positions, same top-1 at all 41; both builds repeat exactly). Cause (strong evidence, not isolated): the numbers only move when experts live in RAM (IQ4_XS is bit-identical with ~0 RAM experts, differs with `--vram-reserve-mib 5000` = 24% in RAM). Heretic 60-token kernel counts, old -> new: fetch_blobs 1280 -> 0, doorbell_publish_res 1280 -> 0, native_gu_multi<13> 2560 -> 1280, native_down_multi 1280 -> 640, dm_combine4 0 -> 1280: the host-planned path fetched each missed expert into VRAM and ran a second grouped GPU pass; the tail runs only resident experts on the GPU and combines the experts it computes elsewhere (CPU pool dots, other rounding), which is also where the speedup comes from. Not a Q5_K kernel bug. Not run: dec_moe_parity (hangs on layer 0 under HIP, its host-ring harness; needs `#define cudaLaunchHostFunc hipLaunchHostFunc` in the shim to even build; --a3b-kq could take (23,12) and (13,13) in its fmt table).
- [x] Strata comparison on the other quants (2026-12-16, served, 600 tokens, temp 1.0/top_p 0.95/top_k 20, median of 5 after dropping the first; Strata = its terminal configs, MTP spec 3 and `qwen4_mtp_mode off`; basalt = `configs/`, the -mtp pack at spec 3 and spec 0): basalt is AHEAD everywhere, so nothing to port from Strata for these quants. code/prose tok/s, IQ4_XS: spec 3 Strata 140/100, basalt 161/116; no spec 84/84 vs 93/93. Heretic Q5_K_M (with the tail change above): spec 3 115/87 vs 157/116; no spec 83/82 vs 98/96. Draft acceptance on code matches (0.81-0.82 vs 0.82, Heretic 0.82 vs 0.79); on prose basalt accepts less (0.57-0.58 vs 0.67-0.68) and is still faster. Caveats: basalt's no-spec rows use the MTP pack at spec 0 (a plain pack is faster, none built for these quants); Strata's no-MTP mode still logs draft acceptance 0.13-0.29 (something else drafts, not checked). Per-launch kernels: Q5_K mmvq and Q6_K equal to Strata (IQ4_XS Q5_K 0.95 vs 0.93 ms/token, Q6_K 0.62 vs 0.60; Heretic Q5_K 1.47 vs 1.45). Strata's "UD-Q5_K_XL" trunk GGUF is the Heretic Q5_K_M trunk (741 shared tensors identical in type and shape); renamed to `Qwen4-35B-A3B-UD-Q5_K_XL-heretic-strata.gguf`. Kernel-time gaps left on IQ4_XS (Strata ahead by ~1.2 ms/token in the trace, invisible end to end): MoE gate/up+down 0.25, Q8_0 dense 0.3, bf16 mmvf 0.19.
- [x] Achieved bandwidth per quant family on the 7900 XT (decode kernels, bytes from GGUF shapes, 8 experts a token, hc tensors counted as 8-bit; peak ~800 GB/s): Q6_K dense 585-670 GB/s, Q5_K dense 450-545, Q8_0 dense ~410, MoE gate/up 390-490, MoE down 280-340, hc8 ~250 and bf16 are latency-bound (small bytes). Dense K-quants are near the limit; the headroom is Q8_0 dense and the MoE kernels (down especially), which every quant uses.
- [x] Architecture-gate audit (2026-12-16, by reading code + the built binary, no CUDA trace): 105 `__CUDA_ARCH__` gates. Method for later: `objcopy -O binary --only-section=.hip_fatbin bin/basalt fat.bin`, split on `__CLANG_OFFLOAD_BUNDLE__`, `clang-offload-bundler --unbundle --targets=hip-amdgcn-amd-amdhsa--gfx1100`, `llvm-readelf --notes` -> per-kernel vgpr/spill/scratch/LDS; join with a rocprof stats csv by demangled name. Result: 4006 kernels, 442 EMPTY (vgpr 0: the sm_80+/sm_90+ bodies), none of them launched in decode on IQ3/IQ4_XS/Q5_K_M (spec 0), so the stale-output bug class (native_q80_mma) is not present on those paths; decode kernels with scratch/spill are 1.1-1.3% of time (verify_attn_merge 160 B, sampler_sort, block_topk) - no spill problem like the upstream gfx1201 port found; hot kernels use 12-62 VGPRs (full occupancy), only verify_attn (210) and the GDN kernels (160-180) are register heavy. Not covered: prompt path, other flags, spec windows.
  The CUDA-only paths this found are separate items below, each with why it is deferred.
- [ ] (deferred) `mid_chain`: a GDN layer's qkv/z projections + recurrence + output projection as one persistent kernel (sm_90+; replaces ~3 launches in each of the 30 GDN layers). Why not now: it is built on dense_tc (wgmma/TMA), so it needs an AMD WMMA dense kernel first; a persistent kernel needs every CTA resident and hands phases over through global counters (design is one CTA per SM for 170 SMs, the 7900 XT has 96 CUs: new deadlock/abort-word risk, and it must stay bit-identical to dense_tc's order); and our launch-removal tests saved only each removed kernel's own time (~1.5 us), so the gain is unproven. Revisit if the spec-3 profile or a gap analysis shows inter-kernel idle dominating.
- [ ] (deferred) `attn_chain`, `qsa_mid`, `qsa_select_cluster`, `gdn_window` cluster paths (sm_90 thread-block clusters). Why not now: AMD has no clusters / distributed shared memory, so each needs a different synchronisation design (global atomics or a CTA-per-unit rewrite), they touch only the 10 attention layers' launches, and no measurement says the separate kernels cost much.
- [ ] (deferred) `dense_tc_*` wgmma/TMA-ring dense Q8_0 and `dense_sk_q8` (wide windows on int8 mma.sync). Why not now: a wgmma/TMA port makes no sense on RDNA3; the real question is Q8_0 dense speed, which runs at ~410 GB/s (60% of peak, 1.5-1.7 ms/token). Strata's equivalent kernels (native_q8_0_packed + small mmvq) total ~1.37 ms on IQ4_XS vs our ~1.68, i.e. ~0.3 ms/token (~3%) and Strata is slower end to end, so it is a modest, AMD-specific kernel job (the rdna_q80_dpp / wmma_t8 kernels are the reference), not a port. Do after the MoE-down kernel.
- [ ] (deferred) TMA expert streaming (`expert_tma`, `expert_tile`, dec_moe_share). Why not now: AMD has no TMA/mbarrier bulk copies, the grouped expert kernels already run at 390-490 GB/s (gate/up); the lagging one is expert DOWN at 280-340 GB/s, which is a plain kernel-tuning job (candidate: next after the spec-3 profile).
- [ ] (deferred) PDL (`pdl_wait` / `pdl_launch_dependents`, no-ops on AMD). Why not now: no AMD equivalent; the 2-5 us "gaps" in rocprof are mostly profiler overhead (see LLM-INDEX), and removing a launch saved only its own time.
- [ ] sm_80 mma "wide" GEMV kernels for multi-row windows (`native_mmvq_wide_*`, `native_gu_mma`, `iq4xs_mma`, `q80_mma`): AMD runs the multi-column dp4a fallbacks. NOT deferred: being measured via the served spec-3 profile (see below).
- [x] Spec-3 window profile (2026-12-16, IQ3_XXS -mtp pack, CLI `--drafter mtp --spec 3`, 400 tokens, 177 rounds, 2.27 tokens/round, rocprof; the served spec-3 run SEGFAULTS at SIGINT shutdown under rocprof ("basalt crash: SIGSEGV at 0x1 in idle") and writes no trace - profile the CLI instead; compare with the spec-0 served profile). One round = 14.3 ms of kernel time (12.4 merged busy) vs 9.75 ms (8.5 busy) for one plain token, i.e. 1.47x the cost for 2.27x the tokens. Where the extra 4.6 ms/round goes: Q6_K dense +1.39 ms (1.77x; includes the MTP draft head, 5 Q6_K single-row launches ~1.3 ms/round, and the 3-column `native_mmvq_multi_kernel<Q6KTraits,3,4,1>`: 43 launches x 34 us vs ~19 us a launch for the 1-column kernel on the same bytes, i.e. ~350 GB/s instead of ~600), experts +0.82 (1.56x, the union of 3 rows' experts: mostly inherent), hc8 +0.67 (1.47x; `hc8_up<3>` 15 us vs 10 us), Q8_0 dense +0.58 (1.34x, `native_small_q80<..,3>` is fine), bf16 mmvf +0.38 (1.56x), GDN +0.23, attention +0.20, sampler +0.13. Idle between kernels per round is about the same as per token (~3.7 ms profiled), so windows do not add launch gaps. Leads, best first: (1) the multi-column Q6_K kernel is off the bandwidth line, BUT Strata's `rdna_q6k_kernel<NC>` is no better (Strata spec-3 profile, same model, 150-token window: NC=3 28 us vs ours 34 us, NC=2 35 us vs our 30 us; per generated token Strata spends 1.90 ms in Q6_K vs our 1.41, total kernel time 7.68 vs our 6.32 ms/token; families per token basalt/Strata: Q8_0 1.01/1.06, hc 0.92/1.16, bf16 0.46/0.33, experts+routing 1.01/1.48, attention 0.36/0.33, GDN 0.44/0.56) - so nothing to port; only an original multi-column Q6_K kernel (weights loaded once, all columns accumulated) could win the ~0.7 ms/round (~5%), unproven; (2) the draft head, ~1.3 ms/round (~9%): 5 sequential Q6_K launches over the 65k frspec vocabulary, cannot be batched since each draft token feeds the next; only a smaller frspec would shrink it (changes acceptance); (3) hc8 up/down and bf16 multi-column kernels at ~1.5x for 3 columns. The sm_80 mma wide kernels are NOT a visible gap: Q8_0 dense at 3 columns costs 1.34x and experts 1.56x, both reasonable.
- [x] BASELINE 2026-12-16 21:00-21:13 (HEAD e59340df7 build; served, bench.py `code`/`prose`/`code-25k` `-n 5`, 600 tokens, temp 1.0 / top_p 0.95 / top_k 20 / presence 0, thinking off; basalt = `configs/*.json` (-mtp pack, kv int8, kv-resident 32768, spec 3, adapt-swaps 12), Strata = its terminal configs (MTP on, K 3, as on disk); one arm at a time on the 7900 XT). Median tok/s of 5 (min-max), basalt vs Strata:
  | model | prompt | basalt | Strata | basalt vs Strata |
  | IQ3_XXS | code | 168.8 (166-177) | 154.3 (152-156) | +9% |
  | IQ3_XXS | prose | 120.1 (111-127) | 116.3 (114-121) | +3% |
  | IQ3_XXS | code-25k | 162.1 (156-171) | 142.7 (139-146) | +14% |
  | UD-IQ4_XS | code | 151.0 (142-158) | 138.8 (137-147) | +9% |
  | UD-IQ4_XS | prose | 117.3 (104-119) | 104.3 (102-111) | +12% |
  | UD-IQ4_XS | code-25k | 143.4 (136-161) | 126.8 (125-137) | +13% |
  | Heretic Q5_K_M | code | 149.9 (144-153) | 115.2 (97-120) | +30% |
  | Heretic Q5_K_M | prose | 110.3 (105-113) | 87.7 (80-90) | +26% |
  | Heretic Q5_K_M | code-25k | 136.7 (127-148) | 107.9 (98-113) | +27% |
  Basalt is ahead in all 9 cells. Draft acceptance (median per run): code 0.76-0.82 vs 0.78-0.81 (equal); prose 0.57-0.58 vs 0.65-0.70 for Strata, which gates drafts with `--spec-min-p 0.3` (so its ratio counts fewer, more confident drafts and is not directly comparable; prose is also where basalt's lead is smallest, +3% on IQ3_XXS: LEAD, check whether basalt has an equivalent confidence gate / what tokens-per-round each gets). Caveat on absolute numbers: they move ~+-8% between sessions (this sweep: IQ3 basalt code 169 and Strata 154, earlier sessions 148-152 and ~143 on similar settings), the ratio between engines stays ~+9-14%, so compare within one sweep. Raw logs: scratchpad `ab4/` (results.jsonl, bench_*.log per arm), not copied into model-configs/bench/results.jsonl.
- [x] Verify-window cost vs width with PERFECT drafts (2026-12-16, plain IQ3_XXS pack, CLI greedy `--spec N --spec-oracle FILE`, code prompt; the oracle file is the greedy continuation (token ids from the `output :` line of a CLI run, indexed by generated position); the plain pack's own output matches it for the first ~185 tokens then a near-tie flips, so only `--max-new 180` is valid, check acceptance ~0.96-1.0). Round cost = tokens/round / tok/s: width 3: 216 tok/s, 2.94 tok/round, 13.6 ms; width 5: 243, 4.79, 19.7 ms; width 6: 270, 5.69, 21.1 ms; width 8: 308 tok/s, 7.71 tok/round, 25.1 ms (plain 1-row ~10.5 ms). So an 8-row window costs ~2.4x a 1-row one and the ceiling with free perfect drafts is ~300 tok/s vs 169 for MTP spec 3 on code: wide windows are cheap on this card because all IQ3 experts are resident (no PCIe/CPU for the union of 8 rows' experts). A real block drafter pays its own draft cost and misses; the upstream doc says DFlash 2 (RadixArk/Qwen4-35B-A3B-Dflash2, 0.8 GB, default drafter in the official packs, `convert.py --drafter DIR --into PACK --undo-dir DIR`) is much faster than MTP on structured output (>7 tokens a window) and a little slower on prose; our packs carry only the MTP drafter, so we have never run it. The NAS reportedly finds it slower: plausibly a 16 GB card spills experts, so wide windows touch many non-resident experts (hypothesis, not checked). Odd and unexplained: `--spec 2` and `--spec 4` with the oracle accept only ~5% (output diverges from the oracle after ~10 tokens) while 3, 5, 6, 8 accept 96-100%; a window-shape-specific numeric flip? Not investigated.
- [x] DFlash 2 block drafter on HIP (2026-12-16 22:10; works, measured, NOT a win on this card). Weights `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache-2.0) in `/var/mnt/S980-A/export/models/Qwen4-35B-A3B-Dflash2/`; pack = COPY of the IQ3 MTP pack with the section added: `Qwen4-35B-A3B-IQ3_XXS-mtp-dflash2.basalt` (`convert.py --drafter DIR --into COPY --undo-dir UNDO`; UNDO must not exist beforehand). Serve it with `"drafter": "dflash2", "spec": 8` (config key `drafter`; the CLI `--drafter dflash2` only runs the drafter-less lookup path: `load/decode.cpp` wires MTP only, so CLI "0 accepted" runs mean nothing). Three AMD bugs found and fixed (all uncommitted): (1) `window_gemm.cu` `resident()` queried occupancy on the NVFP4 stub (`fn == nullptr`): now returns `sm_count()` for a null kernel. (2) `window_gemm_f8.cu`: the BF16 window gemm's 4 stages are exactly 64 KiB dynamic smem, plus the kernel's static smem it is past gfx1100's 64 KiB LDS and the launch fails ("window gemm: invalid argument"): AMD uses 3 stages (only copy/compute overlap changes). (3) `q8_mma.cu` `takes()` returns false on AMD (tiles are sized for NVIDIA's 99 KiB, cp.async/ldmatrix; launch failed as a lazily reported "dyn_conv2_add: invalid argument" because `check()` reports whatever error is pending, so the culprit was the previous launch, found by checking after every statement). MTP re-checked after the changes: code 155-173 tok/s, acceptance 0.82 (unchanged). RESULT (served, bench.py, 600 tokens, temp 1 / top_p .95 / top_k 20, 3 runs): code 167-171 tok/s, acceptance 0.61-0.66 vs MTP 168.8 / 0.80; prose 104-108 tok/s, acceptance 0.48-0.49 (1.7 tokens/window) vs MTP 120.1: equal on code, ~13% slower on prose, matching the upstream note ("a little slower on prose"). The oracle ceiling (~300 tok/s with perfect 8-row drafts) needs acceptance far above 0.65, so on this card the block drafter's drafts are too wrong to pay for the wider windows; the NAS finding (slower) is consistent. Possible follow-ups, none started: `--spec 5/6` or a gate to shrink windows when the draft is unsure; the drafter's own cost (not profiled); drafter + MTP combos (`dmtp`: "the MTP's first token plus a block" is the default in packs that hold both) not tried.
- [ ] Never measured on this card (no Qwen4-35B-A3B GGUF in these quants here): IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M, Q2_K, Q3_K, Q4_0, Q5_0, Q5_1, IQ4_NL (basalt has `Fmt<>` for all of these; Strata's RDNA file covers Q4_K/Q5_K/Q6_K/IQ4_XS/IQ3_S/Q8_0). If one turns up: convert with `--sections-from <IQ3 -mtp pack> --compat-bf16`, run the served A/B, check the tail list (`DM_PAIRS`) covers its gate/up+down pair.
- [ ] IQ3_XXS's own tail is also formats-off (down IQ3_S/21 is not in DM_D_FMTS) but silent: every expert is resident there, so it does not matter.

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

## KV cache (later)

- [ ] look into other KV formats for AMD: Q8_0 (32-value groups, inline fp16 scale; basalt's INT8 KV is 64-value groups with separate scales and
  offset-binary bytes), Q4 / int4, and an AMD form of NVFP4 KV (the `FP4` template path of `verify_attn`, the union/split-D kernels and `kv_stream`
  are still emulated or trapped here).  Smaller KV matters at long context; check quality and the 64 KiB LDS limit for each.
- [ ] try to avoid the fp16 conversion of the INT8 KV: every attention kernel expands the codes to fp16 in LDS (`v_expand8`, union `expand()`) before the
  WMMA.  RDNA3 has an int8 WMMA (`wmma_i32_16x16x16_iu8`): QK^T could run on the codes directly (scale per 64-dim group applied to the partial sums,
  Q quantized to int8) and skip the expand pass and its LDS traffic; PV needs P quantized (or stay f16 for V).  Costs accuracy - compare logits.
- [ ] can kv-resident streaming be added to other models?

## Flash-Next (Qwen3.8) prefill

Profile basis 2026-12-17: `bin/basalt --model Swift-Qwen3.8-Flash-Next-IQ3_XXS-mtp-dflash2.basalt --tokens-file data/bench/prefill.ids
(16671 tokens) --kv int8 --max-context 32768 --max-new 8` under `rocprofv3 --kernel-trace --stats` (results DBs in
`~/tmp/basalt-prefill-1217/{fn,q4}/`), same command on the Qwen4-35B-A3B IQ3_XXS pack for the baseline.
**FN 15190 ms = 1097.5 tok/s vs Q4 4775 ms = 3491 tok/s** (Q4: 2 chunks, FN: 1 chunk of 16896 - FN's 2.33 MB expert blobs raise the
auto cap to 32768).  FN geometry from the GGUF: 48 layers, 24 q heads / 2 kv heads, key 256, 512 experts (10 used), ff 640,
ssm state 128 / group 16 / time_step_rank 48.

- [x] **Attention was 43% of FN prefill and ran the wrong kernel - fixed 2026-12-17 by the native prompt-attention kernel (W)**.
  Diagnosis (kept): the union WMMA kernel's guard (`qsa_prompt_union.cu` `union_impl`: `s.n_head != UHEADS * s.n_head_kv`,
  UHEADS=8) needs 8 q heads per KV head - Q4 is 16/2 = 8, FN is 24/2 = **12** - so prefill fell back to the v3 warp kernel
  (`qsa_prompt_attn_body_warp.inc`): **12 calls x 550 ms = 6.6 s** (per token per QSA layer FN 33 us vs Q4's union 5.3 us).  On AMD
  the warp kernel's m16n8 MMA is the shuffle-emulated helper class (~24-40 shuffles an MMA), its cp.async staging is the shim's
  synchronous load, and 42.5 KiB of LDS left one 4-wave CTA per CU with 824 B of scratch spills.
  Fix: `qsa_prompt_attn_body_native.inc` - an AMD-native per-(query, KV head) kernel modeled on Strata's
  `prompt_attn_wmma_kernel` (the reference RDNA3 implementation): q and the K codes load STRAIGHT into wave32 WMMA fragments from
  global memory (no fragment rearrangement), only each wave's 64-dim V slice goes through LDS (72-byte trimmed rows), the next
  chunk's gathers prefetch in registers, 17,984 B of LDS fits three CTAs a CU, and one M16 tile takes any G <= 16.  It takes the
  int8-union-decline path for any geometry; the warp kernel stays the fallback (`BASALT_QSA_NATIVE=0`).  Declines now say why
  (`include/basalt/kernels/fastpath.hpp`, `BASALT_FASTPATH_WARN` 0/1/2 - once per reason per process by default).
  Results (same command, same profiler as the basis above; re-profile `~/tmp/basalt-prefill-1217/perf/fn-native/`): attention
  6604 ms -> **476 ms** (12 x 39.7 ms, 13.9x; vgpr 184, zero spills, 2.38 us/token/QSA-layer vs Q4's union 5.3); prefill
  15497 -> **8206 ms = 2031.6 tok/s** (bare CLI 1191 -> 2080) - past Strata's 1690-1950 for this model, so the items below are
  the next levers, not gates to 2k.  Q4 untouched: the union guards only gained decline logging (logically identical conditions),
  greedy A/B identical (620 tokens over 3 requests), CLI 3431 vs 3342 tok/s before.  FN native-vs-warp greedy is noise class: the
  engine is deterministic across processes (control run: all 3 prompts identical), the `fact` prompt is identical, and both
  divergences decode to plausible near-ties (token 0: "The user wants a" / "We need to write"; token 90: a mid-reasoning style
  split on a word problem).  temp=1 serve is coherent on both configs (FN 70 tok/s with MTP drafts 75%; Q4 127 tok/s, spec 4,
  drafts 49%).  Known traps hit while verifying (all pre-existing, see the crash entries above): the serve warmup reads latch
  "invalid argument" at --max-context 8192 on FN, and the shutdown SIGSEGV.  Decline path checked with
  `BASALT_QSA_UNION_CAP=1` on both packs (both clean): FN declines (heads) and runs native; Q4 stays on the union's own
  split-D (2974 vs 3431 tok/s - the cap narrows the union's internal tile limit, not a decline), and native at G=8 is
  unreachable for Q4 in production anyway (the union accepts int8 G=8; every other KV format branches before the
  int8 dispatch).
- [ ] FN's own prefill kernel variants run ~3x the a3b-tuned ones per call (namespaces `prefill_flash::` vs `prefill_a3b::`):
  gr_up_mix 96 x 3.1 ms = 0.30 s (a3b: 160 x 1.1 = 0.17), moe_combine<10> 48 x 3.7 ms = 0.18 s (a3b moe_combine<8>: 80 x 1.1 = 0.09),
  hc_read 94 x 2.0 ms = 0.18 s (a3b: 156 x 0.7 = 0.11).  The a3b path got tuned; the flash path has not.
- [ ] `gdn_chunk_kernel_wmma<__hip_bfloat16, 48>`: 36 x 23.2 ms = 0.83 s vs Q4's `<bf16, 32>` 60 x 6.3 ms (per chunk per GDN layer
  23 ms vs 6.3 ms = 3.7x for 1.5x the value heads).  The HV=48 instantiation is the slow one (decode has the same 48-heads note).
- [ ] expert streaming: FN streams 19756 of 24447 expert activations (81%; 25.68 GiB of experts the 13.5 GiB cache does not hold,
  "RAM budget 54.32 GiB holds" them) vs Q4 4949/16305 with 0.00 GiB outside the cache.  Engine-side host time was 89.9 ms and the
  merged kernel busy is 14.3 s of the 15.2 s prefill, so DMA streaming is mostly overlapped - but this profile did not trace
  memory copies (`--memory-copy` not enabled); rerun with it to quantify the H2D volume on the critical path.
- [ ] MMQ on Swift's mixed i-quants (types 42/21/22/20/17/16/18): ~2.6 s total across 3035 calls, avg 0.7-1.3 ms (Q4's formats ~1.0 s).
- [x] gemm16 dense products (FN): 1502 calls, 1642.9 ms profiled after the block-order swap (e519d575a, 2026-12-17: the larger
  operand now rides the grid's fast axis so it is read once - the two big shapes were DRAM-bound on W re-reads at ~90% of peak;
  swapped shapes -26.9 ms, bits identical).  WORKSTREAM CLOSED - every other lever measured and rejected, all recorded in the
  kernel comment + plan-gemm16-amd.md (untracked): BN=64 tiles lose to the per-wave ILP drop (the ~75 TF/s ceiling is
  intra-wave-ILP-bound at 2 waves/SIMD - every 2-CTA/CU tile split has the same problem); 2-deep register prefetch spills
  (live set ~288 > 256 cap, 2.6x slower); ~6% of calls hit a stochastic 2.3-2.5x slow mode (~65 ms, positions random across
  runs, timeline serialized, no clock event - no code fix found); tile-blocked (super-tile) scheduling for T16671xN12288
  TRIED AND REVERTED 2026-12-17 (bits-proven after fixing a non-surjective remap that dropped 78 tiles; clean-run win only
  -2.9 ms vs -13 predicted - 2.3 in-flight regions thrash the 8 MB cache - and BLOCKED=false codegen drifted +6.6 ms net;
  see plan file for the padded-grid bijection and the run-contamination currency lesson).  thin_kernel_amd<false> separately:
  96 calls / 23.9 ms (N<=256).
- Note: ROCm reports `hipDeviceAttributeMultiprocessorCount` = **42** on this 84-CU card (rocminfo says 84; HIP counts half -
  hypothesis: wave32 slots).  Everything grid-sized off `cudaDevAttrMultiProcessorCount` sees 42; the tuning so far was measured
  with it, so treat as a hypothesis, not a known loss.
- Note: the two startup warnings are benign on HIP - the "CUDA 12.0 headers / 71726.43 runtime" check compares CUDART_VERSION with
  `hipRuntimeGetVersion` (ROCm's version in CUDA format; `load/sources.cpp:38`, cosmetic), and "mid_chain: device not covered"
  x2 is the sm_90+ persistent GDN kernel (needs 101376 B optin smem, RDNA3 has 64 KiB) warning once per compiled variant
  (default + `mid_chain_a3b.cu`); both already deferred items.

## DeepSeek V4.1 Flash (deepseek41)

Profile 2026-12-21, `configs/basalt-deepseek41-mix128g.json` (pack with the DSpark drafter grafted in at 23:23), 7900 XT, 265K, 9100 Pro (PCIe 5 x4).
Placement: 7.4 GiB weights + 10.8 GiB VRAM expert tier (41 of 384 experts a layer), 79.6 GiB of experts in RAM, 3240 experts (21.3 GiB) on SSD.

Unprofiled, served (`bench.py`, 600 tokens, thinking off): code ~50 tok/s (accept 0.78), prose ~41 (0.55), code-25k 35 -> 47 -> 53 over three runs
as the expert cache warms. Cold 17.5k-token prefill 52 s = **337 tok/s**.

Under `rocprofv3 --kernel-trace --memory-copy-trace` (server `--engine-bin` wrapper, SIGINT to flush): prefill speed unchanged (51.8 s), decode ~18% slower.

- Prefill (two 17.5k runs): GPU idle roughly half of it. GPU time: `mul_mat_q` 11-15 s, `mqa_tc_fused_kernel<true>` 7.9-8 s (440 x 18 ms).
  The engine's own split for a 16384 chunk: attention 10.5-12 s, ffn 8-69 s (same prompt, swings run to run), Engram ~0.5 s (not a factor).
- Decode (code prompt, 300 tok, 7.3 s): ~3.9 s of GPU kernels, ~2 s of `wait_word_kernel` (GPU waiting on the CPU experts), ~1.4 s of
  gaps (partly profiler). CPU pool 13 workers, ~60 GB/s. Expert cache hit 55-60% warm. Top real kernels: `native_gu2<19,19,160>` 0.7 s
  (150-170 us x 4136), `native_q4k_wmma` 0.4 s, `mqa_tc_partial` 0.3 s; the rest is a long tail.

Avenues, best first (none tried):

- [x] **HIP page-wipe wait stalled long prompts after prefill** (`core/vmm.cpp`): 10 ms of slack was added per released 2 MiB page, so a
  10 GiB tier lend (5188 pages) queued 57.3 s and the reclaim slept out what prefill had not used. The margin is now added once. Measured on the
  cold 17.5k prompt, time after the last chunk: 24.6 s -> 0.6 s (other runs, where prefill itself outlasted the wait, showed none). The six VRAM
  memory tests pass x5, but on kernel 7.3.9 they also pass with no wait at all, and a standalone repro found no corruption: the
  shorter wait is argued from the original measurements (still >= 2.5x each), not re-proven. Cold code-25k after the fix: 24.4 s to first token (52 s before); one reading on a busier box took 73 s, all of it in the chunks.
- [ ] Decode CPU experts: ~28% of the profiled window is the GPU waiting. Pool bandwidth (engine's "TIER final" line): 7 workers 48 GB/s, 13 (auto)
  61-63, 19 50. Raw AVX2 read on idle RAM: 1 thread 28, 8+ threads 75-79 GB/s (DDR5 running at 5800 MT/s, 93 theoretical). So the pool is at
  ~80% with the right worker count: at most ~20% left there. Better lever: fewer CPU experts (more VRAM for the tier; 1.1 GiB free after load).
  Not measured: spin vs compute inside the workers (no `perf` installed).
- [ ] Prefill FFN time (13-50 s for the same 16384 chunk). Not SSD-bound: during 57-87 s prefills the NVMe was busy 10-11 s, ~62 GB, at
  5.5-6 GB/s while busy (the drive does 11.2 GB/s on expert-sized `O_DIRECT` reads), so a perfect reader saves ~5 s at most. The host thread
  spends 28 s of a fast prefill in `hipEventSynchronize`; what those events wait for (H2D copies or kernels) is not split out.
- [ ] Get the 21.3 GiB of SSD experts into RAM (lower `ram-reserve-mib`, stop containers): config-only, but worth less than first thought (above).
- [ ] Drafter: prose accepts 0.45-0.58 (1.5-1.7 tokens a round) vs 0.71-0.84 on code. Sweep `spec` (commented out in the config) and any confidence gate.
- [ ] Not looked at: per-function CPU profile; the run-to-run ffn swing.
- [ ] after optimization, evaluate if exl3 would be a 'free' win due to idle gpu time to absorb the higher decode costs

## Correctness / hygiene

- [ ] bit-level compare against CUDA is not possible (different kernels); per-layer residual dumps would localize sub-noise bugs.
- [ ] fp16-KV attention needs > 64 KiB LDS: only `--kv int8` runs.
- [ ] review the ~150 asm trap sites.

## Formats not working yet / never tested on AMD

- [x] MXFP4 mmq: fixed. The HIP/WMMA branch of the MMQ function table in `src/prefill/mmq/mmq.cuh` had no MXFP4 case (null load/dot/write-back functions, so the kernel wrote nothing).  `prefill_mmq_tiles_test` and `prefill_mmq_mxfp4_test` pass.  The MXFP4 decode and expert kernels are covered by `iq_multi_parity` and `native_expert_parity_mxfp4` (synthetic weights, passing); not yet run on AMD: a real MXFP4 model end to end.
- [x] EXL3 grouped decode and fp16 dequantizer: fixed (`exl3_gpu_parity` passes at every bitrate). Two causes: the shim only had the signed `__dp4a` (the mul1 codebook needs the unsigned overload) and the dequantizer's 128 x 129 float LDS tile (66 KiB) exceeds gfx11's 64 KiB (the padding column is dropped on HIP).  A real EXL3 pack runs end to end (2026-12-22): Qwen4-35B-A3B EXL3-4.17 via `configs/basalt-qwen4-35b-a3b-exl3.json`, coherent
  output; `serve` with `spec: 0`, bench.py code / prose prompts: 77.0 / 75.0 tok/s (decode, median of 3 warm runs). Speculation not retried.
- [x] Unsigned `__dp4a` (EXL3 `mul1` byte sum) is now one `v_dot4_u32_u8` on gfx11 instead of a scalar loop. `exl3_gpu_parity`
  passes; same bench: 78.9 / 77.1 tok/s (+2.5% / +2.8%, one before/after pass, not ABBA, run spread up to 3 tok/s). So the loop
  was not the main reason EXL3 trails IQ4_XS; profile next.
  Profile (2026-12-22, spec 0, 600 tokens): GPU busy 7.2 of 9.4 s; `exl3_rows_kernel<8,0,8>` 2.0 s (25% of summed kernel time,
  ~40 us a launch, 80 a token), `native_small_q80_kernel<false,false,1>` 1.7 s (20%), hc8 up+down 0.9 s, `dm_route` 0.5 s.
  The 0.41-0.45x above compares against IQ4_XS WITH drafting; without it IQ4_XS was ~93 tok/s (LLM-INDEX, 12-16), so ~0.85x.
  Like-for-like (2026-12-22, same build, median of 4 warm runs, code / prose tok/s; `-mtp` pack = `convert.py --sections-from
  <IQ3 mtp-dflash2 pack> --exl3 ... --ngram-from-base`, the drafter IQ4_XS uses): spec 0 EXL3 79.7 / 78.2 vs IQ4_XS (mtp-thin
  pack) 100.8 / 102.8 (0.79x / 0.76x); MTP spec 4 126.3 / 91.6 vs 160.7 / 115.7 (0.79x both), accepted 76% / 57% vs 75% / 56%.
  So the gap is decode cost, not drafting; the 0.41-0.45x and 47% acceptance did not reproduce. This supersedes both estimates above.
  Configs: `configs/basalt-qwen4-35b-a3b-exl3{,-mtp}.json`. KLD still not compared.
- [ ] `prefill::mxfp8` (gfx1100, `src/prefill/moe_mxfp8.cu`) is correct but slow (~1 TOP/s on the MXFP4 products): double-buffer the W8 weights (kNS=1 now) and drop the per-MMA scale shuffles (hoist them out of the k32 loop).
- [ ] EXL3 decode speed on gfx1100: Qwen4-35B-A3B EXL3-4.17 (experts 15.1 GiB, same as IQ4_XS) decodes at 0.41-0.45x IQ4_XS (code 74 vs 164 tok/s, prose 47 vs 114; MTP acceptance 47% vs 56% on prose). Profile it (rocprof the decode step) to see which EXL3 kernels dominate, then tune; also run a KLD comparison against IQ4_XS. Pack: `~/models/Qwen4-35B-A3B-EXL3-4.17.basalt` (converted from turboderp 4.17bpw_h5_ng8 onto the NVFP4 base); A/B harness: scratchpad `ab_serve_cfg2.py` (`AB_CFG_A`/`AB_CFG_B`).
- [ ] `mistral5_kernels_parity` passes on HIP after the Dec 20 rebase, but three NVIDIA-frozen hash checks are skipped there: the second `stream_step` read (`a1`) and its q8_1 codes (a0 and the stream write match after explicit `__fmaf_rn` in `step`/`step_rows` and the `t`/`ss` chains), and the taps==4 hashes of `gdp_conv`/`gdp_prep` (`conv_prompt_parity.hpp`). Their FP64 and GPU-vs-GPU checks hold; find the contraction/expf pattern that reproduces them. `gdp_scan_prompt` now bit-matches all frozen hashes (explicit fma chains), and `q8_1_put` uses `x * rcp(d)` like the fast-math `native_quantize_q8_1`. The two-GPU tensor-parallel (`tp_sync.cuh`, `tp_allreduce`, `tp_head`) and Mistral 5 peer-exchange code compiles on HIP now (atomics at system/agent scope, `wall_clock64` timers) but is untested: this machine has one card. `NVFP4` window GEMM, `fp4_dense` TMA kernels and the `__grid_constant__` tensor-map kernels stay unported (stubs / empty qualifier).
- [ ] Muse Glimmer 1.5 runs on HIP from the **Q4_K GGUF** only (`convert.py --gguf Muse-Glimmer-1.5-30B-INT4-Q4_K-meta-models.gguf --no-vision [--dspark dflash-...gguf] --out X.basalt`; plan, measurements and design notes in `hip-port/glimmer-q4k-plan.md`). NVFP4 and STQ packs stay unsupported (no FP4 matrix cores; STQ kernels are stubs). Done on the Q4_K route: logits vs llama.cpp (KLD 5.8e-4 / 6e-5), DFlash 2 drafter from `dspark/gguf`, WMMA Q4_K kernels (3+ columns), LDS-tiled prompt GEMM, 128-row prompt windows, native-WMMA flash attention for prompt windows. Now (7900 XT, int8 KV): prompt ~559 tok/s (llama.cpp 886), decode 32 plain / `--spec 12-16` 55-57 prose, 87-92 code (llama.cpp with the drafter 46 / 61). 2026-12-22: decode attention moved to the flash kernel, +14-36% plain (see `plan-glimmer-perf.md`). Prompt windows moved to MMQ: ~523 -> ~635 tok/s; the fp16 prompt GEMM item below is superseded while MMQ is on.
  - [ ] **TODO: fp16 prompt GEMM.** The prompt GEMM (`native_q4k_mmq_kernel`) is 89% of prefill at ~34 TOPS; its per-sub-block scale/min epilogue is about a third of its time (53 TOPS with it stubbed out). Idea: dequantize the Q4_K weights to fp16 in the LDS staging (q * sc is at most 945, exact in fp16; fold dm.x / dm.y) and run plain fp16 WMMA against fp16 activations with fp32 accumulation: no epilogue, no activation quantize pass, more precise activations; est. +15-25% (dequant costs 15-20%). Risks: prefill numerics differ from decode's int8 dp4a math (KV cache rounding), a new kernel plus an activation conversion pass; re-check KLD and the long-context identity tests (`glim_code.sh`-style) after. Other GEMM ideas: 128x64 tiles / 8 waves (211 VGPRs + scratch today).
  - [ ] Decode-side: the unfused forward (separate quantize + product per layer, ~800 launches a token); 2-column verify still on the dp4a kernel.
  - [ ] Flash attention: no kernel unit test vs `attn_decode` on random caches; fp8/nvfp4 caches, tree windows and batched segments fall back to the decode kernels; the decode kernels still run on ptx_compat's emulated m16n8k16.
  - [ ] Unsupported on this route: vision, gpu-mode split, `--kv nvfp4` untested; a converter unit test for `arch/museglimmer.py`; prefill windows are capped at 128 rows (drafter ring / head scratch sizing).
