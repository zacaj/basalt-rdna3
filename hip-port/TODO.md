# HIP / RDNA3 port - todo

Tags: [bug] crash or wrong result, [warn] warning/log problem, [perf] speed, [feat] not implemented, [deferred] parked on purpose,
[correctness] verification/hygiene, [note] context only (not work).  Model tags: [qwen4] [swift] (FN) [glimmer] [mistral5] [dsv4] [exl3] [mxfp8].
Area tags: [serve] [cli] [mtp] [dflash2] [prefill] [decode] [kv] [fmt] [trap] [nas].  Items are in priority order, top to bottom.

## Todos (higher priority first)

- [ ] [perf][exl3] re-port the exl3 rows kernel's "MMA accumulator in WMMA layout" optimization (old commit d12edbc4, -30% on the mul1 rows kernel): the 2026-12-23 upstream rebase DROPPED it
      because upstream rewrote the loop; port it onto upstream's `do_half` structure (`rows_mma` / `hip_wmma.cuh` pieces remain, unused).  Measured loss, so first.
      A/B 2026-12-23 (qwen4 EXL3-4.17 mtp, `bench.py run -n 3`, same GPU lock, one pass each, not ABBA; draft accept equal): old tip -> rebased `zac`: code 119.3 -> 103.0 tok/s
      (-14%), prose 88.1 -> 72.1 (-18%).  Attributed (rocprofv3, `code` x3, same config): `exl3_rows_kernel<8,0,8>` 79.9 -> 101.6 us a launch (+27%; 3278 -> 4485 ms total),
      i.e. ~1.2 s of the +1.27 s of GPU busy time; everything else nets out (gdn_commit_lazy / verify_attn variants renamed, `native_small_q80` slightly up, `q80p_screen<64,8>` and `hc8_down<8>` down).
      So the rows kernel IS the regression: re-port d12edbc4 (traces in `/var/home/zacaj/tmp/claude/prof/`, `an.py` diffs them).
- [ ] [correctness][perf][qwen4] `q80_vhead.cu`: upstream dropped `kWideMt`; the fork's HIP `kWideMt=1` (keeps the q80p wide pass within 64 KiB LDS) was not re-applied in the rebase.  Check the
      wide pass's shared memory on gfx11 (may fail to launch or lose occupancy), re-apply if needed.
- [ ] [feat][perf][mistral5] vocab-proxy head (`mx_vhead`: `mx_vscore_kernel`, `mx_packed32`): `mx_vhead_supported` returns false on HIP, so decode scores the full head.  A gfx11 port
      (LDS-pipelined, no cp.async / dp4a pipeline) would roughly halve the head's bytes at decode: potentially a good decode gain.
- [ ] [perf][correctness][mistral5][glimmer] `sdsa_attend_tc` (fp8/int8 tensor-core attend): gfx11 runs `attend_rows_kernel` (bf16 MMA) for every length.  Possibly slower than a WMMA/int8-WMMA
      attend (`wmma_i32_16x16x16_iu8`), and less precise on extreme data: upstream's new `test_attend_stress` fails (max_rel ~8e-2, see KNOWN_FAILING_TESTS.md).
- [ ] [perf][kv][glimmer][qwen4] FP4 KV decode (`kv4_decode8`) is a software E2M1->fp16 decode on HIP (the PTX `cvt.f16x2.e2m1x2` has no gfx11 form): perf unmeasured, check against INT8 KV.
- [ ] [perf][glimmer] `attn_prompt` on HIP runs `attn_decode` per row (no flash-style tile sharing), and upstream's new staged-KV prompt path is bypassed (15 `prompt staged` checks in `museglimmer_kv_nvfp4_parity` fail by design): long prompt chunks cost more than needed.
- [ ] [bug][dflash2][serve][qwen4][swift] Fix DFlash2 support- the engine's `--serve` mode aborts on the first prompt read with speculation on, dflash2 packs:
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
- [ ] [bug][mtp][serve][qwen4] crash after running prose x5 and code-25k x5 on qwen4-iq3:
      [server] error: engine reported mtp: spilling the working K/V failed
      [server] s1 done  pp=55/0c  tg=0  end=error
      12-18 17:27:26 basalt serve: error: mtp: spilling the working K/V failed
      12-18 17:27:26 basalt crash: error: SIGSEGV at 0x1 in idle
- [ ] [bug][mtp][serve][qwen4][swift] crash after running code-25k and then p50 back to back on swift:
      [server] error: engine reported mtp: swapping the K/V failed
      [server] s1 done  pp=26277/0c  tg=0  end=error
      12-17 00:51:38 basalt serve: warning: conversation cache: restoring a parked conversation failed (mtp: swapping the K/V failed); reading the prompt from the start
      12-17 00:51:38 basalt serve: error: mtp: swapping the K/V failed
      12-17 00:51:40 basalt crash: error: SIGSEGV at 0x1 in idle
- [ ] [bug][serve][qwen4] SIGABRT when running qwen4 iq3 with 2x code-25k in parallel:
      [server] s1 read  pp=26175/26180 3976t/s 7s
      [server] s2 read  pp=26179/26180 13t/s 7s
      [server] live | s1 tg=10/600 10.4t/s | s2 tg=7/600 11.9t/s | total 22t/s
      [server] live | s1 tg=39/600 12.2t/s | s2 tg=28/600 9.9t/s | total 22t/s
      12-22 19:27:56 basalt crash: error: SIGABRT in verify batch: waiting for the GPU to finish the window (10)
- [ ] [bug][serve][qwen4][swift] serve shutdown SIGSEGV: `basalt serve --config` on both packs (W build, 2026-12-17) - request completes
      cleanly (end=stop / end=length, DRAFTS line printed), then on the server's stop the engine dies with
      "basalt crash: error: SIGSEGV at 0x1 in idle" before "[server] stopped".  Same signature as the 00:51
      code-25k/p50 crash above (that one had a K/V-swap failure first) AND the user's 12-16 23:36 run
      (cache dir 940fc712322ce9b4) - so it predates this session's changes.  A teardown race?  W's kernels are
      not on the shutdown path.
- [ ] [bug][cli][decode][qwen4] intermittent CLI decode crash (2026-12-17, J sweep): fn-w4096 at J=96 died with "basalt: error: verify:
      timed out at layer 26; device plan: ring 26 published (entries: VRAM 15, peer 0, CPU 65), host flag 26;
      its GPU waits were released and the GPU finished" (exit 1) after prefill completed (2418.8 ms).  A rerun
      of the same cell was clean (no recurrence), and mul_mat_q is prefill-only, so this is unrelated to the J
      knob - a device-plan ring timeout under the CLI's spec-8 windows.  Distinct from the serve warmup's
      invalid-argument latch and the shutdown SIGSEGV above.
- [ ] [perf][mtp][serve][qwen4] BATCH WINDOW + 2 SLOTS + SPEC >= 1: ~30 t/s combined on code-25k (spec:3), vs 140+ t/s single-slot, ~150 t/s combined spec:0
  (code-25k, 26180-token cached prompt, 7900 XT, profiled 2026-12-23, `~/tmp/prof-basalt/trace{,0}/`).  rocprof: spec:3 run = 17.78M
  `__amd_rocclr_copyBuffer` kernel dispatches, 30.86 s of 58.59 s kernel time (52.7%), avg 1.74 us, ~26.5k per window, one per
  ~5 us right after the MTP step-end/sampler (the draft path); spec:0 run = 1,813 total copies (~63 s window, 22.2 s busy).  Same
  pack, same prompt, same server settings, same bench.  Host per window (unprofiled): wait 22-34 ms, host per layer 3.45 ms
  (CPU run 3.34), stage 0.32, 2.36 CPU experts, 62 VRAM hits, 6.38 tokens/window, 5.71 drafts offered (4.37 accepted); spec:0:
  wait 12.8-14.4 ms, host per layer 0.33-1.23 ms, 1.98 tokens/window, 0 drafts.  Confirmed 2026-12-23 (see below): the MTP store path -
  `copy_pages` (stores.cpp:120) -> `cudaMemcpy2DAsync` over pages of an elastic KvArena (rows spanning separate mappings) - the HIP shim refuses the
  pitched copy (cuda_runtime.h:406-431) and re-copies row-by-row through `basalt_memcpy2d_rows`, one tiny `hipMemcpyAsync` per row per array, dumping it into
  the window.  PDL is also absent (0 launches; no AMD equivalent in ROCm 7.17), but the batch window is one replayed graph, so PDL is secondary: the ~26k
  copies are the main GPU-side cost.  The profiled spec:3 run is 2.2 t/s/slot (rocprof inflates) - do NOT trust profiled tok/s; trust the
  kernel-time + copy-count comparison.  CONFIRMED 2026-12-23 (LD_PRELOAD interposer + backtrace, same pack, bench 4 runs x 2 jobs x 40 tokens, ~24 t/s aggregate):
  the pitched-copy refusal fires 624 times (all height 6544-6557 = the ~26180-cell conversation in pages, width 2048 for the
  k_q/v_q arrays, 64 for the scale arrays; ~4.09M row-wise `hipMemcpyAsync` fan-out).  It is not a draft-window cost: the
  refused copies come from the session-restore path, not the speculative decode.  Call chain (backtrace, demangled):
  `Request::restore()` (request_restore.cpp:414) -> `SessionRuntime::copy_from_slot()` (session_write.cpp:456) ->
  `Session::copy_cells_from()` (session.cpp:733-738) -> `Engine::slot_copy_cells()` (slots.cpp:600-614) ->
  `MtpDrafter::copy_store()` (stores.cpp:229-251, held=true) -> `MtpDrafter::copy_pages()` (stores.cpp:139-144) ->
  `cudaMemcpy2DAsync` -> shim refuses the pitched copy (hipErrorInvalidValue) -> `basalt_memcpy2d_rows` row-by-row.
  All in the last ~18 s of the bench (the cached-prompt restore of every job).  Scratch: ~/tmp/prof-basalt/ (interposer,
  trace-backtrace.log, results-backtrace.jsonl).  Next: make the copy path handle the elastic KvArena mappings without
  pitched copies (per-mapping copies in the shim, or bounded row-window copies in copy_pages) instead of the row-by-row fallback.
- [ ] [perf][decode][qwen4] MoE gate/up (still ~32 us a launch, Strata's fused ~20 us; not started, no `native_gu_fused` kernel in the tree, 2026-12-23): port Strata's `native_gu_fused_kernel` (EXP_MODE 8 on gfx11: gate/up + SwiGLU + q8_1
  requantization in ONE launch, the group's activations and codebook grid in LDS; iq_kernels.cu in Strata/engine/src/kernels/cuda, comment "dflash2-kern")
  and stage the IQ3_S / IQ3_XXS codebooks for the down kernel too.  That also removes 2 of the 4 small launches around each MoE layer.
- [ ] [perf][glimmer][decode] Decode-side: the unfused forward (separate quantize + product per layer, ~800 launches a token); 2-column verify still on the dp4a kernel.
- [ ] [perf][mtp][qwen4] MTP draft chain is off (`cond_off_`, conditional graph nodes unavailable on HIP).  Checked 2026-12-23 (code): still true;
  slots.cpp sets `cond_off_` when `capture_cond` fails (~line 201) and drafts then run on per-step graphs.
- [ ] [perf][mistral5] run code -j 1+2 bench with 150k context per, see if parallel 2 gains speed
- [ ] [dense][feat][qwen27] HIP build of the dense engine (in progress 2026-12-23, worktree `~/bin/basalt-qwen27`, branch `qwen27-gguf`,
      `plan-qwen27-gguf.md`): `MODELS=qwen35 ./build.sh` failed in 13 files.  Goes with the IQ item: port what a GGUF-quant pack runs;
      NVFP4 / F8 window kernels only need to compile.
- [ ] [dense][feat][fmt][qwen27] GGUF support for qwen35: there is no `tools/convert/arch/qwen35.py`, packs come from checkpoints only.  Converting
      /var/mnt/S980-A/export/models/Qwen3.8-27B-UD-IQ4_XS-unsloth.gguf stops at "blk.64 has next-n tensors outside the 0 declared draft blocks of 0".
- [ ] [dense][feat][perf][fmt][qwen27] IQ-quant support (IQ4_XS, IQ3) in the qwen35 dense engine, then optimize.  No IQ use in `src/dense` or `src/models/qwen35`;
      existing kernels to reuse: `native_mmvq` (IQ4_XS), qwen4exp `dense_tc` (IQ4_XS, IQ3_S).
- [ ] [dense][feat][fmt][qwen27] thin packs for dense models: `--thin` takes only qwen4exp with routed experts (and NemoChonk).  Needs a pack with
      no `meta.external.experts` and a qwen35 loader that reads the GGUF in place.  After the two items above.
- [ ] [dense][feat][inkling2] onboard+optimize inkling support using /var/mnt/S980-A/export/models/3TB-D/Inkling-2-Mini-UD-IQ3_XXS-unsloth.gguf
- [ ] [perf][kv][qwen4][nas] `--max-context` costs decode speed even with `--kv-resident` (found 2026-12-16, MTP pack, `--spec 3`, sampled, 3 seeds): code on the NAS 5060 Ti
  135 tok/s with no context flags, ~125 at max-context 300000, ~108-113 at 400000 (kv-resident 20480 or 32768 makes no difference in that range);
  prose is unaffected.  `--max-context 400000` alone (no kv-resident) is worse: NAS 80 code, 7900 XT 110 code (-23%), 95 prose (-13%).  On the 7900 XT
  with kv-resident the cost is ~2% (140 vs 143), so it is the same effect but much smaller there (more VRAM left for experts).  Suspect something
  sized by max-context in VRAM (per-cell index / selection buffers) that takes room from the expert cache; find it and see if it can be trimmed
  or kept on the host.  The user runs `max-running 2`, so a high max-context is needed.  Measure with hip-port/bench_mtp.py-style runs plus
  `--max-context N` at 100k/200k/300k/400k, and check VRAM use and the expert-cache size the start-up prints.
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
- [ ] [perf][decode][glimmer][kv] Flash attention: no kernel unit test vs `attn_decode` on random caches; fp8/nvfp4 caches, tree windows and batched segments fall back to the decode kernels; the decode kernels still run on ptx_compat's emulated m16n8k16.
- [ ] [perf][decode][exl3][qwen4] EXL3 decode speed on gfx1100 (the 0.41-0.45x figure is stale: 2026-12-22 measured ~0.79x, see DONE; still open: KLD and a profile).  Qwen4-35B-A3B EXL3-4.17 (experts 15.1 GiB, same as IQ4_XS) was 0.41-0.45x IQ4_XS (code 74 vs 164 tok/s, prose 47 vs 114; MTP acceptance 47% vs 56% on prose). Profile it (rocprof the decode step) to see which EXL3 kernels dominate, then tune; also run a KLD comparison against IQ4_XS. Pack: `~/models/Qwen4-35B-A3B-EXL3-4.17.basalt` (converted from turboderp 4.17bpw_h5_ng8 onto the NVFP4 base); A/B harness: scratchpad `ab_serve_cfg2.py` (`AB_CFG_A`/`AB_CFG_B`).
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
- [ ] [feat][glimmer] implement chunked prompt eval from NVFP4 code for Q4, check for other features missing from Q4
- [ ] [feat][glimmer] consider IQ4,EXL3,STQ quants instead of Q4 for less VRAM use / better speed
- [ ] [feat][glimmer][fmt] Muse Glimmer 1.5 runs on HIP from the **Q4_K GGUF** only (`convert.py --gguf Muse-Glimmer-1.5-30B-INT4-Q4_K-meta-models.gguf --no-vision [--dspark dflash-...gguf] --out X.basalt`; plan, measurements and design notes in `hip-port/glimmer-q4k-plan.md`). NVFP4 and STQ packs stay unsupported (no FP4 matrix cores; STQ kernels are stubs). Done on the Q4_K route: logits vs llama.cpp (KLD 5.8e-4 / 6e-5), DFlash 2 drafter from `dspark/gguf`, WMMA Q4_K kernels (3+ columns), LDS-tiled prompt GEMM, 128-row prompt windows, native-WMMA flash attention for prompt windows. Now (7900 XT, int8 KV): prompt ~559 tok/s (llama.cpp 886), decode 32 plain / `--spec 12-16` 55-57 prose, 87-92 code (llama.cpp with the drafter 46 / 61). 2026-12-22: decode attention moved to the flash kernel, +14-36% plain (see `plan-glimmer-perf.md`). Prompt windows moved to MMQ: ~523 -> ~635 tok/s; the fp16 prompt GEMM item above is superseded while MMQ is on.  Unsupported on this route: see the item below.
  - [ ] [feat][glimmer] Unsupported on this route: vision, gpu-mode split, `--kv nvfp4` untested; a converter unit test for `arch/museglimmer.py`; prefill windows are capped at 128 rows (drafter ring / head scratch sizing).
- [ ] [perf][decode][dsv4][exl3] evaluate if exl3 would be a 'free' win due to idle gpu time to absorb the higher decode costs
- [ ] [perf][dsv4] Not looked at: per-function CPU profile; the run-to-run ffn swing.
- [ ] [feat][fmt][qwen4] Never measured on this card (no Qwen4-35B-A3B GGUF in these quants here): IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M, Q2_K, Q3_K, Q4_0, Q5_0, Q5_1, IQ4_NL (basalt has `Fmt<>` for all of these; Strata's RDNA file covers Q4_K/Q5_K/Q6_K/IQ4_XS/IQ3_S/Q8_0). If one turns up: convert with `--sections-from <IQ3 -mtp pack> --compat-bf16`, run the served A/B, check the tail list (`DM_PAIRS`) covers its gate/up+down pair.
- [ ] [feat][mistral5] parallel support.  Checked 2026-12-23 (code only, not run on HIP): it EXISTS.  `mistral5/adapter.cpp` has `max_slots() = kWindowSegsMax`
      and `pooled_slots() = true`; `session_batch.cpp` runs every slot's rows as one batch window (router, products, experts once over all rows; each slot's
      DeltaProduct + sparse attention on its own state/caches, one stream); every slot's cells come from the model KV pool.  The README row ("no parallel slots
      ... same as upstream") looks stale.  Strata's NemoChonk has no slots either (one request at a time + prefix cache), so nothing to borrow there.
      Open: run `--max-running 2` on the nemochonk config with two concurrent requests, compare each output with its solo run, then fix the README row.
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
  offset-binary bytes), Q4 / int4, and an AMD form of NVFP4 KV (the `FP4` template path of `verify_attn`, the union/split-D kernels and `kv_stream`
  are still emulated or trapped here).  Smaller KV matters at long context; check quality and the 64 KiB LDS limit for each.
- [ ] [perf][prefill][mxfp8] `prefill::mxfp8` (gfx1100, `src/prefill/moe_mxfp8.cu`) is correct but slow (~1 TOP/s on the MXFP4 products, measured before c7f946a39; `kNS = 1` still at moe_mxfp8.cu:25 on 2026-12-23, re-measure first): double-buffer the W8 weights (kNS=1 now) and drop the per-MMA scale shuffles (hoist them out of the k32 loop).
- [ ] [feat][perf][mxfp8][mistral5][glimmer] `mx8_dense` (TMA + block-scaled MXFP8 MMA dense product): stubs on HIP (`*_fits` false, callers fall back to `native_mxfp8_mmvq`).  Potential: fp16 WMMA over the
      MXFP8 blocks like `moe_mxfp8.cu` (e4m3 codes -> fp16 exactly, scale per 32 block).
- [ ] [feat][perf][mxfp8][mistral5] `native_mxfp8_full32` (declines on HIP) and the integrated-GPU `mx_mmvq_cpasync*` kernels (`kCpAsyncOk` false): plain MMVQ runs.  Low value on a discrete card.
- [ ] [feat][dsv4] `dspark_moe` / ds41 attention on HIP use the compat cp.async helpers; `ds41_attn_mqa_parity` `drafter f16/f32 T4` fused-Q8_1 mismatch on tiny-magnitude data is uninvestigated (KNOWN_FAILING_TESTS.md).
- [ ] [correctness][glimmer] `prefill_native_bf16_test` (new upstream, `Gemm::native_bf16`: Q6_K -> f16 gemm -> bf16): 1972 one-ulp differences, uninvestigated.
- [ ] [feat][qwen4] `gdn_window` `rec_tree32`, `dec_gdnf` fused recurrences and the qsa cluster top-k (`query_active_clusters` -> `kUnsupported`): thread-block clusters, no RDNA3 form (no DSMEM); the unfused path runs.
- [ ] [feat][mistral5] `--gpu-mode tensor` two-card TP2 (`plan_tp2`, `gdp_scan_tc`, `prefill_tp2_ops`, `tp_ops`, `tp_ar_wire`): refused with an error on HIP; every `asm` there is `BASALT_HIP_BODY_UNPORTED`.  Single-card box, so low.
- [ ] [feat] `vmm::alloc_host` all-devices form is a stub on HIP.

## Deferred (parked on purpose)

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
