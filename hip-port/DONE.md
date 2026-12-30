# Done

Finished items moved out of TODO.md, grouped under the TODO section they came from.

## Misc

- [x] [perf][decode][glimmer] The "~5.8 ms GPU idle gaps" are a **rocprofv3 artifact** (2026-12-29).  With a profiler
  attached the HIP runtime sends a replayed graph in packet batches of 8, 16, ... `DEBUG_HIP_GRAPH_BATCH_SIZE` (256), and
  the kernel timestamps inside a batch bunch up (durations right, start times overlapping), which leaves holes at the batch
  boundaries (kernels 8, 24, 56, 120, 248, 504, ... of a graph).  Same trace at batch 1 / 64 / 256 / 1e6: union busy
  86 / 28 / 43 / 51%, long gaps 0 / 68 / 50 / 40% of the window, but 85.2-85.4 tok/s, the same 12.46-12.49 s window and
  11.1 s of summed kernel time in all four.  Unprofiled the setting changes nothing either (90-92 tok/s; no doorbell or
  queue setting does).  So Glimmer's decode is GPU-bound: kernels fill ~89% of the time, `q4k_wmma` 76% of them.
  Every "GPU busy %" and ms-gap figure from a trace taken without batch 1 is unreliable, including the decode profile
  table below and the dense-against-MoE split.  `~/tmp/llama-ab/basalt-unattended-1228/prof/gap3.sh`, `gap3.txt`.
- [x] [correctness][prefill][qwen4][swift] the shared prefill GEMM on CUDA (2026-12-28, RTX 5060 Ti, Windows, not the
  NAS): the commit before the move (4abdb8557) against the last step (1560e53f8), served, greedy, MTP, 7 prompts of
  50-7800 tokens, 48 tokens out each: Flash-Next (Signal-2 EXL3 2.68 full pack, experts mapped, expert-cache 3000) and
  Qwen4-35B (UD-IQ4_XS) give the same tokens and logprobs on every prompt.  `prefill_gemm_paths_test` now covers
  `native`, `q8_multi`, `i8` / `i8_multi` and `thin_multi` (CUDA).  `native_bf16`: see TODO.md.
- [x] [bug][fmt][exl3] `convert.py --exl3` with a thin BASE (2026-12-28): it wrote every other section and then crashed
  (`'experts' is not in list`).  It now refuses at the start: the pack is written section by section in BASE's order, so
  BASE needs `experts` and `gguf`.
- [x] [perf][prefill][swift][serve] Flash-Next short reads: **keep the default** (2026-12-29).  On real follow-up
  turns (served chats, cached conversation, 17-33 fresh tokens) the short-read path takes 117-178 ms (220-245 for 32-33
  tokens), `--short-read 0` 309-375 ms: 2-2.5x faster, the reverse of the fresh-prompt measurement of 12-26.  Replies of
  the two differ (different arithmetic).  The ~0.3 s floor of a prompt-path read stands.  Harness: `$S/short/`.
- [x] [correctness][inkling2] Long prompts differ between `max-running 1` and 2: **by design** (2026-12-29).  With
  several slots a prompt is read in pieces that end at multiples of 4096 and no read widens its chunk
  (`prefill_window_rows`, `session_internal.hpp`), so that it takes the same arithmetic alone or beside other requests;
  one slot splits it into equal chunks, up to 8192 rows wide.  Other cut points give other sums.  Each configuration is
  deterministic (cold, repeated and prefix-cached first tokens are bit-identical).  Today: identical to 4200 tokens,
  0.03-0.15 in logprob from 8100 (the 0.67 at 4k of 12-25 did not reproduce).  Nothing to change.
- [x] [perf][prefill][mistral5] NemoChonk prompt scan (2026-12-29): the HIP prompt path now uses the window's
  `gdp_scan` (given a conv row stride) in place of `gdp_gram` + `gdp_scan_prompt`.  Cold reads: 4.5k tokens 2273 ->
  2183 ms, 9k 4109 -> 3917, 17k 8072 -> 7769 (+4-5%).  Strided and packed scans are bit-identical
  (`mistral5_kernels_parity`).  Greedy output differs from before (another summation order).  Neither version is
  bit-exact drafted against `spec 0` or cold against a cached prefix; over 12 prompts they are alike (3 of 12 replies
  part either way, mean logprob gap 0.011).  Strata's wave kernel: not looked at again.
- [x] [perf][decode] `native_wmma_window` in other models' drafted windows: **not taken** (2026-12-29).  Tried on the
  dense engine (qwen3.6-27B IQ4_XS): `code` 70 -> 77 tok/s, `prose` and `code-25k` level, but drafted output stops
  being bit-identical to `spec 0` (today 10/10 prompts x 64 tokens match to the bit; with it up to 0.17 in logprob, two
  replies part) and the draft rate falls 67 -> 62%.  The other engines named keep the same property (qwen4exp says so
  in `verify/projection.cpp`), so the same applies.  **Your call** if 10% on code is worth it anywhere.  Glimmer's GGUF
  packs, which do use the kernel, never had the property: drafted differs from `spec 0` with `BASALT_GGUF_WMMA=0` too.
- [x] [serve] Expert placement reaches `bench.py` (2026-12-29): basalt sent nothing.  `basalt_effective.experts` in a
  reply now has `total`, `vram_slots`, `vram_pct`, `ram_gib`, `ssd`, `ssd_gib` (and the hit and PCIe shares);
  `bench.py` prints "Experts in VRAM" / "Experts in RAM: X GiB (N on disk only)".  The `bench.py` half is in
  `~/bin/model-configs/bench/` (untracked there).  Seen on DeepSeek (9.38%, 46.5 GiB, 7960 on disk) and Flash-Next
  (35.3%, 40 GiB, 0).
- [x] [perf][dsv4] "Performance degraded": **not the engine** (2026-12-29).  Usual config, same hour: the pre-merge build
  (7b1adc0d74a, what gave 31-33 on 12-28) 25.7-28.5 tok/s, today's 25.3-29.0, today's with the PCIe share beside
  spilling off 27.4-28.9.  The old binary's CPU pool itself dropped from 56 to 44 GB/s.  What differs is the machine:
  swap full (8/8 GB), 16 GB of shared memory, other containers running, and only 8 of the engine's 50 GB of RAM
  experts in huge pages (11.6 GiB of 2 MiB-capable free memory: fragmented after 5.8 days up).  Which of these costs the
  speed is not shown; a re-run after a reboot is in `TODO.md`.  The merge did turn the bus on beside SSD spill
  (`fetch_spill_hits`: 18% of lookups, CPU pool 44 -> 35 GB/s), with no measurable speed change either way (mean +4%
  off, inside the run-to-run noise), so it stays.  Older, higher figures (12-22: 35-49) were an earlier state not
  compared.
- [x] [perf][FN] "j=1 is 70, used to be 90-100+": no steady regression (2026-12-29).  The sweep's figure was the first
  `code-25k` after a load.  Usual config today: `code` 93-98 (12-28: 83-110), `code-25k` 78-81 (12-24..28: 80-96, a
  little low; same machine-state caveat as DeepSeek).
- [x] [glimmer][exl3] Muse-Glimmer-1.5-30B-Uncensored (Honkware, EXL3 4.0bpw) runs as a Q4_K pack with DFlash and
  vision (2026-12-29): `llm basalt glimmer-uncensored` (local config).  No EXL3 path for this model: decoded to a BF16
  GGUF and requantized with `llama-quantize --pure ... Q4_K` (plain `Q4_K` is Q4_K_M, 1.16 GiB bigger: too big with
  drafter + vision).  Files in `/var/mnt/3TB-D/models/` (`...Uncensored-exl3sc4-Q4_K.gguf`, `...-Q4K-dflash-vision.basalt`).
  Greedy basalt vs llama.cpp on the GGUF: 9/15 prompts identical for 48 tokens, the rest near-ties.  Pictures and chat
  work.  `spec 12`: code 82.7, prose 58.5, code-25k 57-120 tok/s (follows the draft acceptance, 0.26-0.55).  With vision
  the VRAM reserve is 1591 MiB, so 250k context fits with 1 slot only.
- [x] [perf][prefill][qwen27] `BASALT_DENSE_PROMPT16_ROWS` re-measured with the 64 MiB conversion slices
  (2026-12-29): default 2500 -> 384.  Served prompt chunks on the 27B, ms, MMQ / 16-bit: 192 rows 257 / 339, 256
  351 / 354, 384 485 / 465, 512 823 / 690, 1024 1259 / 984, 2048 2417 / 1889, 4096 4912 / 3861.  Real-text prompts of
  385..4481 tokens give the same greedy ids for 24 tokens with 16-bit on and off (9/10; the tenth parts at a near-tie).
- [x] [correctness][kv][mistral5] `--kv-resident host` output against the resident cache (2026-12-29, NemoChonk, greedy,
  48 tokens with logprobs, `spec 0`, 50k).  **Bit-identical** up to 300-token prompts once both place the same experts:
  host mode leaves more VRAM free and places one or two more per layer, which changes which rows the CPU computes, so
  give it `vram-reserve-mib 610` against the default 512 (243 experts a layer, 233 beside the prompt).  From 512 tokens
  neither mode repeats itself (resident against resident differs too: streamed prompt experts), so no identity claim
  there.  `~/tmp/llama-ab/basalt-unattended-1228/kvh/`.  The decode cost was not remeasured.
- [x] [perf][decode][mistral5][serve] NemoChonk slot investigation (2026-12-29, `max-context 50000` per slot, 2 x N jobs
  of `code` / `prose` 600 tokens, no crash since the `history_flush` fix, squint healthy, ~20.2 of 20 GiB VRAM in use at
  every width).  All slots' tok/s (each request's):

  | slots | MTP `code` | MTP `prose` | `spec 0` `code` | `spec 0` `prose` |
  |---|---|---|---|---|
  | 1 | 115 | 114 | 97 | 97 |
  | 2 | 160 (81) | 149 (75) | 143 (70) | 145 (74) |
  | 4 | 203 (52) | 183 (48) | 213 (55) | 193 (51) |

  So 4 slots give 1.6-1.8x (MTP) and 2.0-2.2x (`spec 0`) over one; MTP is worth 1.19x alone, ~1.05x at 2 and loses at 4.
  On `code-25k` the gain is smaller (110 / 137 / 147 drafted, 8 slots 107; table below).
- [x] [perf] `code-25k` against running slots, every served model (2026-12-29, 7900 XT + 265K, `max-context 50000` per
  slot, the repo configs, 2 runs x N jobs, sampled).  All slots' tok/s as `bench.py` reports it (tokens / time any job
  was decoding, so queueing and prompt re-reads count against it); drafted / `spec 0`.  A width was tried only while the
  one below it gained 3% or more.

  | model | 1 | 2 | 4 | 8 | 16 | best |
  |---|---|---|---|---|---|---|
  | Qwen4-35B IQ3_XXS | 153 | 175 / 150 | 210 / 195 | 170 / **242** | 186 / 177 | `spec 0` at 8 |
  | NemoChonk | 114 | 137 / 120 | **147** / 141 | 107 / 126 | - | drafted at 4 |
  | Swift Flash-Next IQ3_XXS | 80 | 91 / 87 | 90 / 118 | 105 / 124 | 117 / **125** | `spec 0` at 4-8 |
  | Inkling-2 mini | 86 | 95 / 84 | **104** / 100 | 64 / 61 | - | drafted at 4 |
  | Glimmer Q4_K | 77 | 75 / 48 | 80 / **88** | 26 / 53 | - | `spec 0` at 4 |
  | DeepSeek V4.1 Flash | 23 | 34 / 21 | 35 / 33 | 43 / 44 | 50 / **52** | 16 slots, 3.3 each |
  | Qwen3.8-27B (48k: 50k is 12 MiB short of KV) | 47 | 44 / 44 | - / 41 | - | - | 1 |

  - Column 1 was measured again (2026-12-29, one discarded warm-up, then 3 runs; it had been a load and 2 runs): first
    readings 163 / 110 / 70 / 82 / 71 / 22 / 43.  Only Flash-Next moved by more than ~10%, and its runs spread 74-86.
    Glimmer's speed follows the draft rate of each sampled run (66 tok/s at 0.26, 96 at 0.42).
  - Glimmer's KV pool holds about four 32k conversations: at 8 requests wait and re-read their prompts (ttft to 95 s).
  - The 27B runs drafted requests one at a time (ttft of the second 12-15 s), and its drafted 4-slot start is refused
    (1956 MiB of KV needed, 1476 available).
  - Beyond the peak each slot is slow: Qwen4 `spec 0` at 8 is 30 tok/s a request against 163 alone.
  - "Drafting off above X slots" for this prompt: Qwen4 X=4, Swift X=2, Glimmer X=2, NemoChonk X=4, Inkling-2 and
    DeepSeek never (drafted is at least level at every width measured).
  - Data: `~/tmp/llama-ab/basalt-unattended-1228/sweep.jsonl`, `sweep.py`, `sweep/`.
  - **Busy / idle figures here are unreliable** (profiler artifact, see the gaps entry at the top).
  - Decode profiles (rocprofv3 kernel trace, `code` x slots, decode window only; `prof/`).  GPU busy at one slot ->
    at the widest measured, and what holds the kernel time:

    | model | GPU busy | top of the kernel time | what could help |
    |---|---|---|---|
    | NemoChonk | 57% (1) -> 83% (4) | expert gu / down ~35%, `mx_mmvq`, `step_rows` | flat; less host time between windows |
    | Qwen4-35B | 47% -> 50% (8, `spec 0`) | dense Q6 / Q8 `mmvq` 24%, `hc8` 24%, `gdn_commit` 8% | idle is 0.1-1 ms gaps (70%) at GDN -> hc8 and expert -> dense steps; Carnelian's wide-batch matvec for the `mmvq` part |
    | Swift Flash-Next | 64% -> 56% (8, `spec 0`) | `dm_combine4` 14%, `hc8` 16%, `q5k_head` 8% (5 ms a launch), `gdn_commit` 8% | the head and the combine |
    | Inkling-2 | 39% -> 52% (4) | `q8p_chain_gemv` 36% (380k launches of 22 us), `down_sub8`, expert gu | fewer, larger chain-gemv launches |
    | Glimmer | 41% -> 34% (4, `spec 0`) | **`q4k_wmma` 76-83%** | the window WMMA (Strata's `q256` item); and the idle below |
    | DeepSeek V4.1 | 54% -> 59% (8) | `wait_word` 44% (a kernel polling for CPU experts: real work ~33%) | CPU expert share |
    | Qwen3.8-27B | 49% (1) | Q5 `mmvq`, `wgemm` | - |

    The expert models are host- or CPU-bound at every width: the card is 17-60% idle while slots wait.
- [x] [bug][mistral5][serve] Drafted NemoChonk crashed with 2 or more running slots (found 2026-12-29 by the slot sweep:
  `SIGABRT in batch window`, a GPU page fault).  A merge-integration bug: upstream's `history_flush` embedded the queued
  MTP history rows with `embed_rows`, the BF16 kernel, and the thin pack's embedding is Q4_K.  Large token ids read
  past the table (the fault), small ones gave the drafter garbage.  It now calls `embed_plain`.  2 slots, `code` /
  `code-25k` all slots: 154 / 145 tok/s (before the merge 139-154 / 136), acceptance as before.
  `session_tp2_draft.cpp` makes the same BF16 assumption: two-card TP2 only, NVIDIA, not touched.
- [x] [perf][qwen4] Which qwen4exp-only paths should move to common code (read through 2026-12-29, nothing built):

  | path | who has it | worth moving? |
  |---|---|---|
  | dense prompt product (`prefill::DenseGemm`) | Flash-Next, Qwen4, qwen35, mistral5 (Glimmer partly) | **inkling2** is the one to add: `mul_mat_q` is 44% of its prefill kernel time (deferred item); deepseek41, hy4flash, ernie55, gemma4, glm5next not looked at |
  | device-planned MoE tail | Flash-Next, Qwen4 | yes for mistral5 / inkling2 (already a TODO item); on Flash-Next it is ~18% of decode against the host plan |
  | expert copy-ahead on prompts | Flash-Next, Qwen4 | maybe (already a TODO item: measure link idle first) |
  | kernel fusions (gated residual, GDN, attention) | Flash-Next, Qwen4 | maybe (already a TODO item) |
  | usage-ranked VRAM swaps (`SwapRanker`), PCIe admission | Flash-Next, Qwen4 | no: the other engines learn placement through `core::ExpertTier` |
- [x] [perf][decode][stq][exl3][qwen4] Stage the trellis codebook in LDS in the grouped down kernel?  No (2026-12-29):
  tried with `stage_iq_grid` in `native_down_multi_kernel`, and on the 7900 XT the launch got slower, 30.9 -> 33.5 us
  (Gyro-L thin pack) and 28.9 -> 32.0 us (Gyro-M), ~3,700 launches each under rocprofv3.  A down block does 8 rows,
  too few to pay for copying 4 KiB in.  Reverted.
- [x] [perf][decode][exl3][qwen4] STQ packs with a rate per expert (2.0 / 3.0 bpw, `-same-*` splices) missed far more
  than their slot count implies (2026-12-29).  Their VRAM slots are as long as the expert the start put there, and the
  swap ranking paired the i-th hottest cold expert with the i-th coldest resident whatever the sizes; the pairs that did
  not fit were then dropped, and paired the same way next round.  Each hot expert now takes the coldest resident whose
  slot holds it (`tier_rank.hpp` `by_layer`; layers of one size rank as before).  7900 XT, `spec 0` greedy, hit % of the
  last `code` request / `code-25k`, and `code-25k` tok/s:

  | pack, VRAM experts | hit before | after | tok/s before -> after |
  |---|---|---|---|
  | STQ 2.0, 1,024 | 46 / 15 | 56 / 56 | 45 -> 57 |
  | STQ 3.0, 1,024 | 50 / 23 | 57 / 58 | 45 -> 55 |
  | STQ 2.0, 5,900 | 75 / 68 | 96 / 92 | 61 -> 68 |
  | STQ 3.0, 5,900 | 80 / 71 | 96 / 93 | 61 -> 67 |
  | EXL3 2.0 (one size; control) | 62 / 63, 97 / 94 | the same | - |

  Short `code` / `prose` gain 0-11%.  On the HDD the packs' n-gram table stalls long prompts into the watchdog; these
  runs used `ple-io ram`.  The tail trades a prompt loan makes still skip per-expert layers (`serve/kv.cpp`), not
  measured.  `~/tmp/llama-ab/basalt-unattended-1228/stqhit.py`, `stqhit.jsonl`.
- [x] [perf][decode][qwen4] Should HIP turn the device-planned MoE tail off to get PCIe expert reads?  No (2026-12-29,
  7900 XT + 265K, MTP, one slot, `code` 6 x 600 / `prose` 4 x 600, 2 server starts, IQ3_XXS thin packs, sampled).
  Flash-Next: default 97, 96 / 75, 76 tok/s; `dm_tail=0` 79, 80 / 65, 61 (6-7% of routed experts over PCIe);
  `dm_tail=0,pcie_admit=1` 83, 80 / 66, 67 (4.8% over PCIe, hit 96.0 -> 97.0%).  So the host plan costs ~18% and
  admission wins back little of it.  Qwen4-35B holds every expert in VRAM here: all three alike (186 / 124).
- [x] [perf][correctness][glimmer] Batched segments take the flash attention kernel, as lone windows do (2026-12-28; was
  the deferred "flash attention for batched segments").  2 undrafted slots are bit-identical to solo now (all differed).
  All slots' tok/s, `batch_identity` 300 tokens, 2 / 4 / 8 slots: undrafted 39 / 68 / 112 -> 46 / 80 / 127, `spec 12`
  84 / 113 / 110 -> 93 / 121 / 118.  The museglimmer parity tests fail as before, no new ones.
- [x] [bug][mtp][mistral5] NemoChonk draft acceptance fell after the merge (0.66 -> 0.62 served; 2026-12-28).  Upstream's
  keys-only shortcut in `sdsa_keys` skipped the query rows of the QKV weight as MXFP8 rows; a thin pack's K-quants are
  another size, so every row the drafter's cache got from accepted tokens was wrong.  Served `code` / `code-25k`, two
  starts each, pre-merge / merged / fixed: acceptance 0.664 / 0.617 / 0.665, tokens a window 2.15 / 1.97 / 2.23, tok/s
  114 / 109 / 119.  The fix matches the full product token for token.  Upstream has the same code.
- [x] `BASALT_HIP_NO_CONTRACT_SOURCES` against upstream's successor files (2026-12-28): every unit that compiles the
  shared MoE code is listed; `iq_*`, `mmvq_multi`, `dec_moe_*`, `mistral5_{kernels,sdsa}` parity fail only on the known
  `dec_moe_parity_kq` peer-math rows (31) and the new EXL3 `v8_dev` cases.
- [x] [bug][glimmer][vision] A Q4_K pack ignored pictures: they arrive inside `prefill_chunk` (`prefill_pictures_as_text`),
  and `body_q4k`'s windows embedded the placeholder tokens (2026-12-28).  A window now stops at a picture's edges and a
  picture window reads its rows.  Served, Q4K-dflash-vision pack: a solid red picture was "Black" before, "red" now.
- [x] [perf][prefill][glimmer] The LDS bank remap in `attn_flash_kernel` (2026-12-28): -6% of its prompt-window time
  (461 -> 435 ms at 4k tokens, under 1% of the read), decode rows unchanged, same greedy output.
- [x] `dequant_bf16_test` against the removed `dequant_f32` / `dequant_bf16`: already fixed, both come from
  `tests/kernels/dequant_forms.hpp` now and the test builds (checked 2026-12-28).
- [x] [perf][prefill][qwen4] A HIP slice size for the hyper-connection steps (`hc_slice_tokens`): none helps (2026-12-28).
  16.7k-token CLI read, 3 runs each, one slice (current) / 512 / 1024 / 2048 / 3072 tokens: Qwen4 IQ3_XXS 4049 / 4240 /
  4105 / 4079 / 4018 ms, Flash-Next 6688 / 7186 / 6868 / 6797 / 6730 ms.  3072 is within noise of one slice.
- [x] [bug][fmt][exl3] `convert.py --sections-from BASE` with a thin BASE and `--exl3` or `--checkpoint` is refused at the
  start now, instead of failing after writing sections (2026-12-28).
- [x] [perf][kv][glimmer] The prompt windows' buffers were allocated per slot and in no VRAM plan (127 MiB a slot with the
  16-bit path), starving the KV pool from 5 drafted slots (2026-12-28).  One set each for the main and side scratch now,
  planned with them.  All slots' tok/s at 4 / 5 / 6 / 8 slots, 16k context, `auto`: 162 / 131 / 110 / did not load ->
  153 / 163 / 148 / 144.  Solo output bit-identical; a cold 32k read unchanged (890 against 887 tok/s, 3 each).
- [x] [bug][glimmer] Drafted Q4_K did not load with 2+ slots, and undrafted took 1226 MiB of scratch (2026-12-28,
  from `0fcc2bcdb`): the batch logits and the drafter's block were sized by the 1024-row prompt window.  They now have
  the batch window's rows (64 at most).  Main scratch at 16k context, 2 and 4 slots drafted: ~2700 -> 608 MiB.  `code`
  at 1 / 2 / 4 slots, all slots' tok/s: drafted 87 / 105 / 162, `spec 0` 32 / 42 / 79.  The 16-bit prompt products now
  also need 256 rows or more (`kPrompt16Rows`): lookup and batch windows of 17-64 rows were converting whole weights.
  Batched output was not bit-identical to solo before or after (TODO.md).
- [x] [perf][prefill][qwen27][mistral5] 64 MiB conversion slices for the 16-bit GEMM in the dense engine and NemoChonk
  too (were 8 MiB; 2026-12-28).  Served cold `code-25k` read, two starts each, alternating: qwen3.6-27B 799/804 ->
  877/882 tok/s (+10%), NemoChonk 2100/2101 -> 2110/2135 (+1%).  Same bits (a slice split does not change a sum).
- [x] [perf][prefill][glimmer] Prompt windows' products on the 16-bit GEMM, converting each weight in 64 MiB slices
  (2026-12-28, from Carnelian's approach).  Served `code-25k` read 725 -> 818 tok/s, 141k 540 -> 594; CLI 16.5k tokens
  21.9-22.5 -> 18.7-19.0 s, IQ3_XXS pack the same.  Closer to llama.cpp than MMQ was (20 prompts: top-1 20/20, mean
  |dlogp| 0.015 against 0.024, max 0.044 against 0.098), not bit-identical to it; decode and drafting do not run it.
  The 8 MiB slice the shared helper was timed with cut Glimmer's 19968-wide matrices into 208-row slices, 4x slower,
  which is why converting had looked slower than MMQ.  SwiGLU values seen: up to 173 (FP16 ends at 65504).
  `BASALT_GLIMMER_PROMPT16=0` goes back.  See [plan-carnelian-port.md](plan-carnelian-port.md).
- [x] [bug][prefill][mistral5] Routed prompt reads (upstream's `prompt_routed.cpp`: the CPU computes the experts with
  few rows) gave non-finite logits on NemoChonk (2026-12-28): the path ran the MXFP4 expert products on a thin pack's
  GGUF experts; it now takes `experts_thin`.  CUDA with a thin pack likely had the same fault (not run).  **On**, left
  to upstream's judgement of each read, after one HIP change: until a routed read has run it judges from the decode
  windows' job time, which declined every read for good here, so the first read of 2048 tokens or fewer is routed.
  Served, forced against staged: 1.25k 1.23 -> 1.04 s, 1.6k 1.26 -> 1.24, 2.25k 1.38 -> 1.50, 3k 1.60 -> 1.83, 6.4k
  2.93 -> 3.27; judged, it now takes the faster at each.  Reads of 1024 tokens or fewer go through the decode windows.
  A routed read's bits differ (the CPU rounds).  qwen4exp's CPU experts are for chunks below `stream_all_min()` only.
- [x] [perf][prefill][mistral5] NemoChonk's BF16 prompt products (`gemm_xb`: the router, the decay projections) on
  `gemm16` instead of the library (2026-12-28): 402 ms of kernel time -> about 60 in a 16.7k read (CLI 8394/8420 ->
  7945/7977 ms), cold 25k served 2159-2161 -> 2250-2276.  Logprobs move by up to 0.27 from 512 tokens on; against
  llama.cpp (15 prompts, 1000-2000 tokens) the new build is as close as the old (top-1 15/15, mean |dlogp| 0.067
  against 0.073).
- [x] [perf][prefill][mistral5] NemoChonk's prompt read was 9-12% slower after the upstream merge (2026-12-28):
  upstream's `panel_score_grid` gives the indexer scorer about one block per query panel on a 7900 XT, looping over
  every key tile (`idx_panel_scores_kernel` 446 -> 1045 ms in a 16.7k read).  HIP keeps a block per tile and panel and
  one key buffer.  Cold 25k served, `spec 0`: 2135 before the merge, 1873-1952 merged, 2159-2161 now (2108-2113 with
  drafting).
- [x] [bug][glimmer][serve] a second long request stalled and `--stall-seconds` ended the engine (2026-12-28): the
  outgoing conversation's cells came off the card one `hipMemcpy` per 272-byte row (~27 us each), because HIP refuses a
  pitched copy over the KV pool's separate mappings.  The shim now halves a refused copy (`vmm_copy2d_test`): parking
  33k tokens 23 s -> 135 ms, 141k over 60 s -> 542 ms.  It was not about the prompt repeating.
- [x] [perf][prefill][glimmer] Q4_K prompt windows of 1024 rows instead of 128 (2026-12-28): `code-25k` read 583 -> 694
  tok/s, 141k 427 -> 485, for about 400 MiB more VRAM.  Not bit-identical to the 128-row windows (logprobs up to 0.04).
  The drafter's q8_1 rows go in slices of 256.  See [plan-shared-prefill-gemm.md](plan-shared-prefill-gemm.md) step 5.
- [x] [feat][kv][glimmer][mistral5] `--kv-resident host` on HIP (2026-12-28): `vmm::map_host` maps pinned host memory
  into the card (`host_vmm_test`), and Glimmer's Q4_K path stages host layers as upstream's other packs do.  Glimmer is
  bit-identical to the resident cache (17 prompts to 38k tokens, 64 drafted tokens each), about 1 GiB less VRAM at
  180k, and much slower to decode at long context (141k: 77 -> 48 tok/s drafted, 26 -> 12 undrafted).  NemoChonk runs,
  identity not shown yet (TODO.md).  Numbers: [plan-glimmer-kv-stream.md](plan-glimmer-kv-stream.md).
- [x] [perf][prefill][qwen27] the dense engine's prompt products on the 16-bit GEMM for chunks of 2500 rows or more
  (2026-12-26; `BASALT_DENSE_PROMPT16_ROWS`, 0: off).  `code-25k` prompt +11.6%.  Shorter chunks stay on MMQ: each
  16-bit chunk converts all the weights.  See [plan-dense-gemm16.md](plan-dense-gemm16.md).
- [x] [perf][prefill][fmt] FP16 converters for every weight format, and each timed against MMQ (2026-12-26).
  `dequant_f16` now also reaches Q2_K, IQ1_S, MXFP4, NVFP4, MXFP8 and the trellis types through the decode kernels'
  unpackers; `dequant_f16_parity` checks all 28 formats (ggml reference except Q4_0 and trellis) and is in ctest.
  W 12288 x K 3072, random weights, `gemm16_blocks` with 8 MiB slices against MMQ (MMQ's time includes its activation
  quantize; the 16-bit side does not include f32 -> f16).  MMQ ms / 16-bit ms:

  | rows | Q2_K | Q6_K, NVFP4, IQ2_S, IQ2_XS | Q3_K..Q5_K, Q5_0, Q5_1, IQ1, IQ3 | Q8_0, IQ4_NL, IQ4_XS, Q2_0, MXFP4, IQ2_XXS |
  |---|---|---|---|---|
  | 2048 | 2.54 | 1.39-1.57 | 1.22-1.45 | 1.07-1.23 |
  | 4096 | 2.56 | 1.77-1.88 | 1.41-1.64 | 1.26-1.59 |
  | 16384 | 2.42 | 1.65-1.88 | 1.49-1.70 | 1.42-1.50 |

  At 64 rows the 16-bit path is slower (0.44-0.52x).  Its time hardly depends on the format: converting is 0.1-0.26 ms
  of 2.3-2.8 ms at 2048 rows.  Error against FP32: 2-3e-4 rel RMS, MMQ 5.3-6.0e-3.  Not timed (no MMQ form): Q4_0,
  MXFP8, trellis.  Bench and log: `~/tmp/llama-ab/basalt-quant16/`.
- [x] [perf][prefill][mistral5] NemoChonk dense prompt products on the 16-bit GEMM (2026-12-26): K-quant weights are
  dequantized to FP16 in 8 MiB slices and run on `gemm16` (moved out of qwen4exp to `src/prefill/gemm16.cu`, with
  `gemm16_parity`).  code-25k prompt read 1918 -> 2098 tok/s (+9.4%), expert placement unchanged.
  `BASALT_M5_DENSE_MMQ=1` goes back.  Details: [plan-nemo-gemm16.md](plan-nemo-gemm16.md).
- [x] [ci] lint and tests in `hip.yml` (2026-12-26): upstream's checks minus the file length limit. Debug traces and
  the fork/exec test are in the two `.allow` files. Run in an Ubuntu 24.04 container without a GPU: Python 3983 passed,
  CPU C++ 223 of 225 (the two excluded are in `KNOWN_FAILING_TESTS.md`). `inkling2/kernels/tp2_comm.cu` is in no build
  target and does not compile under HIP.
- [x] [correctness][batch][qwen4] two concurrent requests gave different greedy replies from the same requests alone
  (2026-12-25): a kernel path difference, not a leak between slots; fixed.  Drafting on and off both showed it (served,
  spec 0: 0 of 3 rounds matched).  On AMD a solo window runs the unfused GDN chain (no thread-block clusters), while a
  batched window of a 2048-wide model took the split segmented recurrence (`batch_gdn_in_place`), which rounds
  differently; per-layer per-row hashes had equal inputs, gate, z and qkv and a different `y` q8 at the GDN layers.
  `batch_gdn_in_place` is now false where `dec_gdnf_mode()` is 0, so a batch runs the chain's segmented kernels.
  IQ3_XXS: `--diag-batch-check` 287 of 288 windows differed before, 0 of 288 after (spec 2 and 4, two prompts); served
  concurrent = solo at spec 0 and 4.  Speed with two requests unchanged (old/new/new/old, `bench.py -j 2 -n 3`: code
  spec 4 113.2-114.9 old, 113.9-115.0 new; code-25k 100.8-104.6 / 100.6-102.5; spec 0 the same within 1%).
  Other slot models: Inkling-2 passes the check (144 of 144).  Swift passes with `--expert-cache 6000` (144 of 144) and
  fails with `auto`, control pass included (also with `--adapt-swaps 0`): the cache shrinks as batch window graphs are
  built, so experts move to the CPU, which rounds differently.  That is placement, so expected.  Mistral 5.5 and
  qwen35 were not rerun (they matched in earlier checks).  Use a fixed `--expert-cache` for this check on any model
  whose experts do not all fit.  Logs: `~/tmp/llama-ab/basalt-batchdet/`.
- [x] [bug][kv][swift][serve] "kv=fp8 fails to load swift" (2026-12-24): no longer reproduces.  `fp8` is not one of
  qwen4exp's `--kv` formats (fp16, int8, nvfp4, k8v4, k8v5): CLI and `serve` now refuse it at the flag, with that list.
  The SIGABRT was `opt_in_check`'s `abort()` on a failed shared-memory opt-in (on purpose); "in idle" is only the phase
  the crash handler prints.  fp8 where a model lists it runs (inkling2, mistral5 on the CLI; deepseek41's default).
- [x] [bug][serve] thinking-budget wrap-up stalls with `prompt-cache: 0` (2026-12-24): as designed, no code change.  A
  wrapped-up reply takes more than one engine request, and with the cache off each reads the whole prompt.  Traced on
  Glimmer: the capped pass, then a 2-token pass (the thinking opener's tokens do not count against the budget, so the cap
  is reached 2 short), then the wrap-up pass: two extra reads (41 s each at 24.7k tokens).  With the prompt cache on (the
  default) there is no pause at all.  Only test configs set 0; keeping a reply's live state with the cache off would touch
  parking, batch slots and yielding.  For `bench.py` with `prompt-cache 0` use `--set thinking_budget_tokens=4000`.
  Script: `~/tmp/llama-ab/basalt-bugs/wrap.sh`.
- [x] [correctness][hygiene] "4 bf16 products still go to hipBLASLt" (2026-12-24): none during a request.  The Swift and
  Qwen4 prefill traces have 7 and 11 Tensile (`Cijk_`) calls, all before the first request's embedding (load, warm-up).
- [x] [trap][correctness] trapped Blackwell kernels "not yet reached" (2026-12-24): the `gqa_mma` f16-accumulate MMA is
  emulated since 92f3f1d2f, and `qsa_prompt_union_tile`'s trap is compiled for non-gfx11 targets only.
- [x] [perf][decode][qwen4] fusing the `quantize_q8_1` launches into their producers: not done, 1.8% of kernel busy time
  without drafting (item 14's profile), under the 5% bar.  The rest of that item stays in TODO.
- [x] [correctness][glimmer] `prefill_native_bf16_test`'s 1972 differences (2026-12-24, 2c683809c): RDNA3's fp16 WMMA
  rounds its FP32 accumulation up to ~2 ulp off even when every product and sum is exact (hipBLASLt on the same inputs:
  0 differences), so sums on a BF16 tie, or that cancel to zero, round the other way.  Kernel kept; on HIP the test now
  accepts only a BF16 rounding of a value within 2^-22 x (sum of term magnitudes) of the exact sum.
- [x] [correctness][mtp][swift] Swift greedy replies depended on the drafting width (2026-12-24, 874767b9e).  One kernel
  cause: `native_mmvq` takes a WMMA kernel for Q4_K from 3 columns, which sums in another order (GDN out projection,
  shared expert, PLE keys); those now use `native_mmvq_width_free`.  With expert placement held fixed (temporary equal
  cache slot counts, `--prefill-cpu-share 0 --adapt-swaps 0`) the CLI's row hashes and 300 tokens are identical at
  `--spec 2/4/8`.  In normal serving Swift can still differ by width, and that is left as is: CPU and GPU experts round
  differently, and which run where moves with the width (verify buffers change the cache's slot count, 9093 / 9071, the
  prefill's borrowed slots, adaptive swaps).  Served speed, A/B/B/A on Swift IQ3_XXS: prose 74.0 / 74.8, code-25k
  83.6 / 82.0, code 102.7 / 96.8 with acceptance 0.77 / 0.75 (at equal acceptance the same).  A Q4_K output head (none
  of the packs here) would still use the WMMA kernel over a window.
- [x] [correctness][mtp][qwen4] drafts depended on earlier requests (2026-12-24, ef9e4916a): `Session::reset()` had no
  caller and the lone slot's draft threshold (`solo_cum_`) was never reset, so each request began with the last one's
  learned threshold and second-tier countdown.  Both now start over, per slot, with a request's first read.  With prompt
  cache and `adapt-swaps` off, four repeats of a prompt accept the same count (190 of 400, `draft_n` 297-301); the
  reported 74% / 69% spread did not reproduce there before or after.  Default settings after: 68-70%.  A smaller
  leftover is in TODO.
- [x] [correctness][mtp][serve][qwen4] greedy replies depended on the draft width (2026-12-24).  Two causes, neither a compile
  flag: (1) an fp16 WMMA is 1 ulp off when a zero operand meets a nonzero one, so a 2-row INT8 `verify_attn` packet differed
  from the rows alone (the shorter row's P = 0 against the longer row's V): V is zeroed past each row's end, and
  `qsa_verify_attn_parity` passes (4 of 10 INT8 cases failed) and is registered again.  (2) `serve`: a chat prompt learned its
  cap only from the engine's PT line, so the thinking budget ended the pass with a soft stop, one token late in some 2-row
  windows, and everything after the wrap-up text differed.  A prompt that cannot be clipped now caps the pass up front (a
  clipped one, near the context's end, still soft stops).  Qwen4-35B-A3B IQ3_XXS: 4 of 4 prompts identical at `spec 0/2/4/8`
  (before: 3 differed); CLI row hashes identical at `--spec 2/3/4/8`.  EXL3 and STQ (`same-*` packs) are identical between
  `spec 0` and `4` when every expert is in VRAM; with 283 of them in RAM they differ, as CPU and GPU experts round differently.
- [x] [correctness][kv][serve][qwen27] a turn read from a restored conversation differed from the same turn continued in its
  slot: does not reproduce on this build (item 19's two-turn script: identical logprobs in the slot and after eviction by a
  24- and an 1100-token request).  Which change since removed it was not traced.

- [x] [ci] HIP build and release workflow (2026-12-24): `.github/workflows/hip.yml`, plan in `plan-release-ci.md`.
  AMD's ROCm 10.2 apt repo has no rocWMMA, rocPRIM or hipCUB package; `tools/hip_rocm_apt.sh` takes the headers from
  `rocm-libraries` tag therock-10.2. Checked in containers: clean build (471 s on 4 cores), the archive on a runtime-only
  Ubuntu 24.04, Qwen3.8-27B served on the 7900 XT at 33.1 t/s. First release `v0.11.0-hip.1` (2026-12-25) tested the
  same way from its public download: 33.4 t/s.
- [x] [perf][mtp][qwen4] the MTP draft head was an exact pass over the whole vocabulary (2026-12-24).  Not a kernel
  problem: none of the local qwen4 packs carries `mtp/draft_vocab` (the GGUF and `--sections-from` routes do not add it;
  only `--checkpoint` conversion does), so the shipped `data/draft-vocab/qwen4-mtp.txt` (24,000 ids) was never used.  An
  A3B pack without the section now gets that list at load for its MTP drafter (`--draft-vocab none` = the whole head;
  packs with a DFlash2/DMTP section are left alone).  Served `bench.py`, spec 4, 3 runs an arm, 2-3 arms, median t/s:

  | pack (draft head) | code | prose | code-25k | accepted (code) |
  |---|---|---|---|---|
  | Gyro-M (Q8_0), before -> after | 165 -> 194 | 106 -> 120 | 155 -> 177 | 0.79 -> 0.79 |
  | IQ3_XXS (Q6_K), before -> after | 161 -> 179 | 111 -> 124 | 147 -> 159 | 0.76 -> 0.745 |

  A Q6_K head also got the 512 context rows (tokens of the prompt and the reply that the list lacks) at the 2048 width:
  without them IQ3 code accepted 0.70 and ran at 169.  Code on IQ3 still accepts slightly less than over the whole head
  (code-25k 0.775 -> 0.74): names the list lacks and the conversation has not shown.
  Greedy replies: 3 of 4 short prompts identical; the fourth differs from 1064 characters on IQ3, where no-spec, spec 2,
  spec 4 and spec 8 all differ from each other too (the window-width item in TODO).
  Other drafters: Inkling2 already uses its shipped list.  qwen35's DFlash2 scores all 248,320 Q5_K rows (its short list
  covers NVFP4/F8 heads only); profiled, verify and draft head passes together are 8.5% of decode, so the drafter's share
  is about 4%: left.  Scripts and logs: `~/tmp/llama-ab/basalt-mtphead/`.
- [x] [dense][perf][inkling2] first optimization pass (2026-12-24; `bench.py`, 3 runs, tok/s, before -> after):

  | | code | prose | code-25k decode | 25k read |
  |---|---|---|---|---|
  | no drafter | 73.3 -> 78.6 | 73.6 -> (not re-run) | 57.2 -> 64.6 | 800 -> 2100 |
  | DSpark | 98.4 -> 102.0 | 74.2 -> 79.6 | 66.1 -> 73.7 | 800 -> 2110 |

  * Prompt attention (`bd9e42b8e`, `attn_prompt_wmma.cuh`): the flash kernel ran on emulated m16n8k16 MMAs; native 16x16
    WMMA: 2.5 -> 25 TFLOP/s in `inkling2_prompt_parity`'s own timing, all four K/V formats, same errors against the CPU
    reference and `attention_decode`.
  * INT8 decode attention (`b9c928e70`): `v_dot2` for Q K^T and P V, V transposed in LDS, P through LDS instead of a
    shuffle per key: 108 -> 69 us a launch at 30k cells.  Not bit-identical to before (fp16 query and P); INT8 error
    against the CPU reference 1.8e-4 -> 2.6e-4; greedy replies the same on 5 of 6 prompts, the sixth parts late.
  * Tried and dropped: the Q8_0 projections' GEMV (`native_q8p_chain_gemv`) with 16-byte loads a lane in the same chain
    order: bit-identical, but 72 tok/s before and after (37.6 vs 39.4 us a launch).
  * The `code-25k` token-count difference (basalt 30827, llama-server 38131) is not a tokenizer fault: the request says
    `tool_choice: none`, for which basalt renders no tool definitions (`forced_call`); with `auto` it counts 38061.
  Scripts, traces and logs: `~/tmp/llama-ab/basalt-item22/`.

- [x] [hygiene] `-Werror=return-type` on the HIP build (2026-12-24): clean over the whole build.
- [x] [dense][feat][inkling2] `inkling2` is in `build.sh`'s default MODELS (2026-12-24, 73 tok/s on `code`; the rule: 40).

- [x] [dense][feat][inkling2] Inkling 2 Mini on the 7900 XT (2026-12-24), from unsloth's UD-IQ3_XXS GGUF: converts,
  loads, serves (`configs/basalt-inkling2-mini.json`, int8 KV, 32k), greedy text matches llama.cpp (identical on long
  in-context-recall prompts; per-layer outputs over all 48 layer visits agree to quantization error), with its DSpark
  drafter.  Pack: `/var/mnt/S980-A/export/models/Inkling-2-Mini-UD-IQ3_XXS.basalt`.  `bench.py`, 3 runs, tok/s:

  | | code | prose | code-25k decode | 25k read |
  |---|---|---|---|---|
  | basalt | 73.3 | 73.6 | 57.2 | 800 |
  | basalt + DSpark (accept 67/50/69%) | 98.4 | 74.2 | 66.1 | 800 |
  | llama.cpp, no drafter (1 run) | 51.2 | - | refused (38131 tokens) | - |

  * Converter (`d17805785`): the UD files give each i-quant gate/up tensor a per-expert `.scale`.  It was dropped, so the
    experts came out ~16384x too large and the output was noise; it is now folded into each block's FP16 step.
  * HIP port (`5aaa48376`): inline PTX through `ptx_compat`, TF32 rounding/MMA bodies, tiles narrowed to fit 64 KiB LDS,
    `attn_split` for int8 decode, `experts.cu` tile kernels off (they fault).
  * Drafter (`09e7b47e5`): `tools/convert/dspark_graft.py --gguf <dflash DSpark GGUF> --into PACK --undo-dir DIR`; Q8_0
    block products on AMD (no NVFP4 window GEMM) plus a Q8 SwiGLU pair.  Greedy output unchanged by drafting on the
    5 test prompts.  llama.cpp refuses this drafter GGUF (its `markov_w1` has the padded vocabulary).

- [x] [dense][perf][qwen27] qwen35 reaches the 40 t/s bar with a DFlash2 drafter and joins `build.sh`'s default MODELS
  (user rule 2026-12-24, drafted speed counts).  Two things were missing: `convert.py --gguf` had no way to pack a drafter
  (`--drafter` now takes llama.cpp's `dflash` GGUF or z-lab's directory, thin or full; `dflash.*` tensors in the `gguf`
  section), and the loader rounded the drafter's Q8_0 matrices to NVFP4 planes, which AMD has no window GEMM for (SIGSEGV in
  the first window; they stay Q8 planes on HIP, `decode_drafter`).  Served `bench.py`, 3 runs, int8 KV, UD-IQ4_XS +
  Q8_0 DFlash2, t/s (accepted): code 65 (58-72, 0.58-0.76), prose 40 (0.41-0.46), code-25k decode 43 (0.56-0.63), 26k
  prompt 655.  Without drafting 33.  Pack `Qwen3.8-27B-UD-IQ4_XS-dflash2-thin.basalt` (4.5 GiB) on S980, config
  `configs/basalt-qwen38-27b.json`.  Logs: `~/tmp/llama-ab/basalt-q27draft/`.
- [x] [dense][feat][fmt][qwen27] thin packs for dense models (2026-12-24): `convert.py --thin` takes qwen35.  The pack is
  `meta.external` format 3: its `gguf` section holds only the BF16 roundings (token embedding, GDN a/b), every other
  tensor names its shard and offset, and the engine reads both through one view of the pack (`TensorInfo::source`,
  `GgufFile::file_of`; qwen35's loader queues each tensor from the file that holds it).
  27B UD-IQ4_XS: 2.4 GiB pack instead of 15 GiB (`Qwen3.8-27B-UD-IQ4_XS-thin.basalt` on S980, beside the GGUF).
  Verified against the full pack on the 7900 XT: `--verify` OK (754 tensors read in place), every logit of a 256-token
  serial prompt + 24 generated tokens bit-identical, served greedy replies and logprobs identical, same VRAM placement.
  Load 1.5 s vs 0.9 s (one sample).  qwen35moe (routed experts) is not covered.  `model_file_test` also had a stale
  message from `aeb29eaf7` (fixed).
- [x] [dense][perf][qwen27] IQ4_XS / IQ3 speed in the qwen35 dense engine (2026-12-24; 27B UD-IQ4_XS, 7900 XT, int8 KV,
  served, `bench.py` without drafting, tok/s; llama.cpp on the same GGUF: 35 / 720):

  | | code decode | prose decode | 26k prompt read | decode after it |
  |---|---|---|---|---|
  | before | 13.4 | 13.4 | 305 | 9.2 |
  | after | 33.2 | 33.1 | 660 | 25.6 |

  * Decode (`af61b9eaa`, `f4e64a823`): every matrix ran MMQ with an 8-column tile for one row (93% of the decode).  Windows
    of up to 8 rows now quantize to q8_1 and run matrix-vector kernels for every GGUF quant (`native_mmvq`, or `iq_mmvq`
    for IQ4_XS, IQ3_XXS/S, IQ2, Q2_K: IQ4_XS is 58 vs 71 us a call there).  `BASALT_DENSE_MMVQ=0`: as before.  A column's
    bits do not depend on the window up to 8 rows.  Greedy replies were text-identical to MMQ's.
  * Prompt attention (`1ae2488ac`): the int8 kernel ran on emulated m16n8k32 int8 MMAs, 60% of a 26k prompt's time (53 s
    profiled).  Native gfx11 WMMA (`gqa_prompt_wmma.cuh`): 7.6 s, and closer to FP64 (6.9e-4 vs 1.05e-2 against the
    int8-rounded queries).  Cost: a row moves by 1-2 ulp with the chunk length (fp16 WMMA is not exact on zero operands;
    KNOWN_FAILING_TESTS.md).
  * Decode attention (`80dd94196`): the same emulation, 2.3 ms a call at 26k cells (17 layers: ~39 ms a token).  Native
    gfx11 form (`gqa_decode_wmma.cuh`, same splits and partials, the merge kernel unchanged) for causal rows of every K/V
    format: 1 row x 12k cells 860 -> 264 us, 8 rows 4.2 -> 0.69 ms.  Also passes bitwise checks the old kernel failed
    (queries at a 4-byte offset, ntl=1 device segments).  Drafter windows stay on the old kernel.  `BASALT_GQA_EMU=1`: the
    old kernels for both.
  Checked: greedy replies (3 short, one 3.4k prompt) and two concurrent slots match solo; `gqa_attn_parity` (only its
  known and new prefix checks fail), `gqa_window_parity`, `gqa_far_parity`, `dense_kv_k8v5_parity`, `dense_ops_parity`
  pass.  Not tried: k8v5 or fp16 served, qwen35moe/inkling2 (they also use these attention kernels).

- [x] [dense][feat][qwen27] the four leftovers of the HIP dense engine (qwen35, 2026-12-24; IQ4_XS pack):
  * Windows over 16 rows: the split GDN recurrence (AMD's only one for a lone window) now takes up to 32.  This was not only a
    drafter matter: a served second turn ending in an assistant prefill reads a tail of 17-32 rows as the first decode window and
    exited the engine ("dec_gdn_rec_split: invalid arguments").  `dec_gdn_parity`'s split modes (build the target, run by hand:
    not registered in ctest on HIP) agree at T 17..32 with T <= 16 and the verify kernels, bar one Q4_K combination that differs
    by one q8 byte from T=9 on, as it does with the old 16-row cap.  Served replies with a 23-row tail match the uncached ones.
  * `--kv fp16` (and `k8v5`): the prompt kernel needed 84 KB of LDS (now 3 warps / 48 query rows on HIP) and then its P V
    used an fp16-accumulate MMA that was never ported (`mma16816_h`, fp32 accumulate + one rounding now).  120 greedy tokens on a
    3.4k prompt: fp16 identical to int8, k8v5 coherent with small wording differences.  Prefill 532 t/s (int8 661), decode 13.
    The same fault was reachable on qwen4exp with `--kv fp16`.
  * `dense_ops_parity`: the fault was `bf16_rows_dot` (Blackwell tf32 MMA), which the qwen35moe prompt-chunk router and inkling2
    also use; a fp32-FMA HIP kernel replaces it.  The test passes and runs in ctest again.
  * Parallel slots (`max-running 2`): no code needed.  Four prompts (one 3.4k) solo and in concurrent pairs give identical greedy
    replies with `prompt-cache 0`; a pair takes the time of one (13 t/s each).  Two chats with the cache on run cleanly.

- [x] [perf][feat][mistral5] parallel 2 (`max-running 2`), checked and measured 2026-12-24 on NemoChonk, INT8 KV, `max-context 150000`
  (per slot, so each request can reach 150k; two 137k-token prompts were read and decoded side by side).  No code change.
  Served `bench.py`, `prompt-cache 0`, `--set thinking_budget_tokens=4000` (the prompt files' 300-token budget otherwise makes each
  reply wrap up, and with the cache off that re-reads the whole prompt).  tok/s, `-j 1` -> `-j 2` aggregate (each request):

  | | code | prose | 2 x code-25k, wall seconds, one after the other -> together |
  |---|---|---|---|
  | MTP (default) | 116 -> 151 (76) | 113 -> 140 (71) | 39 -> 38 |
  | `spec 0` | 94 -> 138 (69) | 94 -> 137 (69) | 42 -> 40 |

  Long prompts gain nothing: prompt reading and decode time-slice the card (the first request decodes at ~29 tok/s while the
  second's prompt is read, which slows from 1870 to 1420 tok/s); no time is lost either.
  Correctness: served greedy replies with drafting off and `diag-tier-frozen` were coherent and, alone against concurrent pairs,
  mostly identical (the code reply in 4 of 4); where they parted it was at near-ties.  Replies do not always repeat even alone
  (adaptive draft widths and the expert tier's CPU/GPU placement change the rounding).  `--diag-batch-check` fails on HIP for a
  reason that is not the slots: see the row-count item in TODO.  Method: frozen tier; `BASALT_M5_TRACE=1 BASALT_M5_NOGRAPH=1`
  plus temporary dumps placed the first difference at ulp size in block 0 and its first jump at block 9's sparse attention;
  logs in `~/tmp/llama-ab/basalt-item18/`.
  VRAM: during the first benchmark pass (with the reply wrap-ups) the kernel logged "Not enough memory for command submission"
  and squint crashed and came back (09:19-09:23); the later passes logged none.  2 slots run this card close to full.
- [x] [perf][mtp][kv][qwen4] view the draft K/V stores in place with `kv-resident` (2026-12-24): measured, not done, nothing to
  gain.  Upper bound measured with `mtp-window 0` (the stores are then viewed in place, and two slots draft in one pass)
  against the default windowed copy, served IQ3_XXS MTP `spec 4`, 2 slots, old/new/new/old: code+prose combined 150.0 / 149.0
  -> 148.0 / 140.0 tok/s, code-25k x2 77.8 / 63.2 (stall) -> 75.9 / 76.2, acceptance unchanged.  Kernel trace: `copy_rows_kernel`
  is 0.13% (short prompts) and 0.05% (25k) of the two-slot window.
- [x] [perf][mtp][qwen4] MTP draft chain off on HIP (no conditional graph nodes, per-step graphs; 2026-12-24): measured, not
  done.  GPU idle between a draft step and the next (`mtp_step_end` -> next step's first kernel: the whole host round trip)
  is 10 ms of 4.77 s = 0.2% of a one-slot decode window (median 29 us a step), 0.18% with two slots, 0.07% on code-25k.
  Logs: `~/tmp/llama-ab/basalt-items1617/` (`analyze.py`, `gaps.py`).
- [x] [bug][serve][qwen4][swift] serve shutdown SIGSEGV (`basalt crash: error: SIGSEGV at 0x1 in idle`), and the same
  SIGSEGV after the two K/V errors below.  Cause: `vmm::release_range` / `vmm::release` were `bool` functions with no
  `return`; clang emitted no `ret`, so execution ran on into `vmm::map`, whose `ret` jumped to 0x1 at every VRAM range
  release of a teardown (after `QUIT`, and after `return 1` on an engine error).  Fixed by 7a94cb44f (2026-12-18); the last
  served crash was minutes before it.  Confirmed 2026-12-24: the 12-17 binary `bin/basalt-d3`, run on the Qwen4 IQ3_XXS
  pack and sent `QUIT` under gdb, faults in `~ElasticArray` below `release_range` (its code has no `ret`); the current
  build exits normally under gdb after `QUIT` (swift twice, Qwen4) and after an injected K/V swap failure.
- [x] [bug][mtp][serve][qwen4] `mtp: spilling the working K/V failed` after prose x5 + code-25k x5 (Qwen4 IQ3_XXS).  Cause:
  HIP refuses a pitched 2D copy over several VMM mappings; the shim's row-by-row fallback (a6e66cf2e, 2026-12-18) and
  `kv_copy_rows` (c990c63ec) came after the crash.  Re-run 2026-12-24, 400k context, 2 slots: prose -n 5, code-25k -n 5,
  then both with -j 2: 34 requests, no errors, clean exit.  No other direct `hipMemcpy2D` / `hipMemset2D` calls bypass the
  shim.
- [x] [bug][mtp][serve][qwen4][swift] `mtp: swapping the K/V failed` after code-25k then p50.  Same cause as above.  Re-run
  2026-12-24 on swift: code-25k, p50, code-25k x2, p50 x2: no errors, clean exit.
- [x] [bug][serve] an engine that ended on a batch window's error showed the engine log's last line as the reason: the
  engine prints a scheduler `INFO` line after `ERR`, and the server only kept an `ERR` that was the very last line
  (found while injecting the failure above; test in `serve/tests/test_process_run.py`).
- [x] [bug][cli][decode][qwen4] intermittent `verify: timed out at layer 26` (fn-w4096, J sweep), fixed 2026-12-24.  Not a
  ring bug: the CLI counted nothing it allocates after sizing the expert cache (`late_bytes` returned early without
  serve), so the verify arena, graphs and runtime came out of the 700 MiB reserve.  On the 20 GiB card driving a display
  the kernel then evicted buffers to GTT: the same cell decoded at 0.4-15 tok/s, 2 of 5 runs failed with `the device
  arena (152 MiB) does not fit`, and `dmesg` showed `Not enough memory for command submission` (it took down the squint
  mirror service).  A stall past the ring watchdog is the original timeout (inferred; the timeout itself did not recur in
  these runs).  After: 14 runs at 8 tokens and 6 at 64, 15-16 and 20-21 tok/s (one 10), no kernel errors.  The CLI still
  ends about 200 MiB short of the reserve (~500 MiB free in decode); where that goes was not found.
- [x] [perf][kv][glimmer][qwen4] FP4 KV decode on HIP, measured and fixed (2026-12-24).  Served `bench.py`, tok/s code / prose /
  code-25k (decode), 25-26k prompt read in brackets; `~/tmp/llama-ab/basalt-items89/`:

  | KV | Glimmer Q4_K, spec 0: before -> after | Qwen4 IQ3_XXS, spec 0 | Qwen4, MTP spec 4 |
  |---|---|---|---|
  | int8 (unchanged) | 31.6 / 31.6 / 30.6 (587) | 100 / 100 / 97 (3500) | 160 / 112 / 149 |
  | nvfp4 | 30.6 / 30.6 / 23.6 (419) -> 31.5 / 31.5 / 30.5 (600) | 87 / 87 / 84 (2300) -> 101 / 101 / 98 (2300) | 145 / 98 / 135 -> 160 / 111 / 145 |
  | fp8 | 28.1 / 28.0 / 20.6 (354) -> 31.0 / 31.0 / 29.5 (570) | | |

  The software E2M1 decode was not the main cost (on Glimmer's old kernel nvfp4 was faster than int8 on the same kernel):
  the formats fell onto emulated-MMA kernels.  (1) `kv4_decode8` now goes through one `v_perm_b32` per four codes
  (checked on the GPU for all 65536 code words in both halves).  (2) Qwen4: `verify_attn` (native gfx11 WMMA) takes NVFP4
  rows (`verify_attn_nvfp4` was 193 us a launch against int8's 31), a row a block at any window width;
  `qsa_verify_attn_parity` passes all NVFP4 cases, bitwise the rows alone.  (3) Glimmer: `attn_flash_kernel` takes every
  cache format (it took F16 and I8 only); `museglimmer_attn_parity` has flash cases for all four against the FP64 reference.
  Left: Qwen4's nvfp4 prompt read (TODO).  Flash-Next has 12 query heads a KV head and runs neither verify kernel: unchanged.

- [x] [perf][correctness][mistral5] sparse attention on native gfx11 WMMA (`sdsa_attend_wmma.cuh`, 2026-12-24); replaces the emulated
  bf16 m16n8 that stood in for `sdsa_attend_tc`.  NemoChonk-thin-mtp, int8 KV, served, arms alternated old/new/new/old:
  cold 25k prefill code-25k 1832 -> 1922, prose-25k 1814 -> 1903 tok/s (+4.9%).  Kernel time: whole-row (prefill) 1416 -> 797 ms
  over 208 launches (1.8x, now 6% of prefill), chunked (decode) 61 -> 25 us a launch; decode itself unchanged within noise
  (attention was ~4% of it).  `test_attend_stress` passes (max_rel 8e-2 -> 7e-4) and so do the `sdsa_attend vs fp64 reference`
  checks: the error was Q and P*vs rounded to bf16.  Q is now staged as fp16 value + residual (two products) and P*vs is scaled
  by 256 (small ones were FP16 subnormals).  All 10 mistral5 tests pass.  Muse Glimmer does not use this kernel (the item's
  glimmer tag did not apply).  Not done: the row kernel is still far from the card's WMMA rate, but another 2x would be only ~3%
  of prefill.

- [x] [perf][decode][stq][qwen4] STQ vs EXL3 leftover: int8 GEMVs of 4+ columns run 3 columns a launch — measured, not
  worth a wide kernel (2026-12-24).  Profile of the original STQ-4.000bpw pack (`ple-io ram`, MTP spec 4, `code`):
  `native_q8p_chain_gemv` is 804 ms of 3.8 s busy, but the launches after a split window's first (the ones a wide
  kernel would absorb) are only 204 ms of the busy union = 4.4% of the 4.6 s span, and that is a ceiling (it assumes
  they become free).  On the trellis-only packs (IQ3 base, `native_small_q80` 3+2) the same ceiling is 1.4-2.5%.
  The pack's drafter is not the lever either (EXL3's grafted on: longer drafts, same t/s).

- [x] [correctness][perf][qwen4] `q80_vhead.cu` on gfx11 (2026-12-24).  The `kWideMt` part was already back (the
  2026-12-23 SIGABRT fix pins one row tile: 46 KiB of LDS).  Exercising it found two real problems:
  (1) **The Q8_0 head was corrupted at load** (`cccb37ead`): clang moved `q80p_pack_kernel`'s code loads past
  `__syncthreads` because its in-place pointer was `__restrict__`, so threads read bytes others had rewritten (25 of 100
  packs of 4k rows wrong; ~0.1% of a 248k-row head, different rows each load).  Only packs with a Q8_0
  `output.weight`: Gyro-M, Gyro-L, EXL3-4.17 (IQ3_XXS / IQ4_XS / Q5_K_M have a Q6_K head, Swift Q5_K).  Rule for HIP:
  a kernel that rewrites its own input across threads must not declare it `__restrict__`; check the ISA order
  (`llvm-objdump --offloading`, loads and `s_waitcnt vmcnt(0)` before `s_barrier`).  `q80p_unpack` and `i8p_pack` were
  compiled in the right order and lost the qualifier too.  `q80_vhead_parity` had hidden this by being gated off on HIP;
  it repeats the round trip now and is registered again.
  (2) **5+ row windows were very slow** (`2d8b196ae`): the wide pass emulates its int8 MMA (36 GB/s, 19 ms a pass) and
  the two-stage screen takes 2-3x the exact pass past 4 columns.  AMD runs both on the rows kernel (same bits).
  Served, Gyro-M + DFlash 2 drafter file, spec 8, 2 rounds A/B, tok/s: code 100 -> 180, prose 53 -> 102, code x2
  50 -> 112.  MTP spec 4 unchanged (the gate keeps most windows under 5 rows).  This is also why EXL3's DFlash 2 row in
  the table below lost so much (86 -> 47 prose): its head is Q8_0.  That table's EXL3 DFlash 2 numbers are stale.

- [x] [feat][mtp][dflash2] option to override drafter pack contents with external files (2026-12-24): `--drafter-file FILE`
  (config `drafter-file`).  FILE is a `.basalt` whose `mtp/*`, `dflash2`, `dmtp` sections and metadata replace all of the
  pack's (another pack of the same model, or a drafter-only file from `convert.py --for-pack`: a DFlash2 directory, a
  llama.cpp `dflash` GGUF, or an `mtp_fetch.py` directory).  The draft layer's hyper-connection matrices live in the
  pack-wide hc8/hc_fp8 tables, so those are swapped too.  The disk conversation cache's identity includes the file.
  Unusable files stop the start (missing, no drafter, other width/depth/vocabulary, lacking the `--drafter`, `--spec 0`).
  Checked, served `bench.py` 2 runs, code / prose tok/s (accepted), Qwen4 IQ3_XXS pack, spec 4:

  | drafter | code | prose |
  |---|---|---|
  | pack's MTP | 170 (0.78) | 113 (0.55) |
  | `--drafter-file`, copy of its MTP | 174 (0.80) | 114 (0.56) |
  | copy with the HC matrices zeroed (proves the file's are used) | 107 (0.59) | 95 (0.46) |
  | UD-IQ4_XS pack's MTP (`--drafter mtp`) | 167 (0.79) | 110 (0.54) |
  | DFlash2 drafter-only file from the HF directory, spec 8 | 160 (0.65) | 101 (0.50) |

  The HF-directory route writes the same `dflash2` bytes as `--into`.  Swift with the GGUF DFlash2 (Q4_0): 71/54 tok/s
  (0.50/0.35) against the pack's own 73/55 (0.52/0.39), tensors cosine > 0.995 to the HF copy; llama.cpp stores
  `target_layers` one higher than the HF config.  Not done: an MTP layer in llama.cpp's GGUF form is not read (needs the
  requantize-to-Q2_0 importer, see TODO); `--mtp-source` for a drafter-only file is only tested on a synthetic
  directory (`test_drafter_file.py`; no fetched MTP directory here).

- [x] [perf][gyro] The two Qwen4 Gyro GGUFs (M: TQ2_T; L: TQP6 gate/up, TQP7 down) run on the 7900 XT (2026-12-24).
  CPU rows (scalar, AVX2), GPU grouped decode through the int8 codebook, fp16 dequantizer for the prompt, and the
  files' Hadamard folding (decode rotates the activations, the prompt dequantizer turns the weights back). Packs are
  thin, converted with `--ple-gguf` (the files are `-noPLE`) and `--sections-from` the IQ3_XXS pack (MTP, vision);
  local configs `configs/basalt-qwen4-35b-a3b-gyro-{m,l}.json`.
  Verified: `tq_parity` (all six types, folded and plain: AVX2 == scalar bits, GPU against CPU rows and experts);
  coherent greedy replies on both. No reference engine for token-level comparison (stock llama.cpp lacks the types,
  Strata has no Qwen4 Gyro config) and no quality eval.
  With `expert-cache 2048` (80% of gyro-M's experts on the CPU) the replies stay coherent, 87-118 t/s on those prompts.
  Served `bench.py`, 3 runs, MTP, t/s (code-25k: decode / prompt):

  | pack | code | prose | code-25k |
  |---|---|---|---|
  | Gyro-M | 168 | 107 | 162 / 3317 |
  | Gyro-L | 160 | 108 | 142 / 3189 |
  | IQ3 (2026-12-23) | 170 | - | 156 / 3632 |

  Profile (26k prompt): the trellis experts are not behind IQ3's (about 0.86 vs 1.05 s of GPU time). The prompt gap is
  the GGUFs' all-Q8_0 dense weights (q8 GEMM 1.0 vs 0.47 s). Left alone, each under 5%: the prompt dequantizer
  (0.31 of 4.65 s busy) and the grouped down kernel reading the codebook from global memory (33 vs 24 us a launch
  against IQ3's, about 2% of decode).
  Not done: AVX-512 rows; peer / split / tensor modes are refused; the files' own blk.40 MTP layer is unused.

- [x] [perf][gyro][stq][exl3] Qwen4 packs that differ only in the trellis experts, and an optimization pass (2026-12-24).
  `convert.py --splice BASE.basalt --experts-from DONOR.basalt` gives a pack the donor's routed experts (the routers
  must match; donor experts in GGUFs stay external).  Packs `Qwen4-35B-A3B-same-{gyro-m,gyro-l,iq4xs,exl3,stq}.basalt`
  on S980, configs `configs/basalt-qwen4-same-<tag>[-nospec].json` (local).  Base: the IQ3_XXS pack (dense Q8_0 +
  Q6_K, PLE, MTP, vision).  Every section but `experts`, `experts.layout` and `meta` has the same SHA-256; `meta`
  differs in the donor's own keys.  Expert types (gate, down, up): Gyro-M 144 144 144; Gyro-L 148 149 148; EXL3 4.17
  168; STQ 4.0 212; IQ4_XS (not trellis, a reference) 23 12 23.  No trellis donor has a non-trellis expert matrix.
  Served `bench.py`, 3 runs, `--max-running 2`, spec 4, int8 KV.  t/s; MTP cells: (accepted, tokens a round).
  Prefill: a cold 26k-token prompt.

  | pack | MTP code | MTP prose | MTP code-25k | no-spec code | prose | code-25k | prefill |
  |---|---|---|---|---|---|---|---|
  | IQ3_XXS | 167 (.77, 2.48) | 115 (.57, 1.53) | 150 (.75, 2.28) | 99 | 98 | 96 | 3950 |
  | IQ4_XS | 146 (.74, 2.34) | 108 (.55, 1.55) | 139 (.76, 2.36) | 92 | 87 | 89 | 3918 |
  | Gyro-M | 162 (.76, 2.50) | 113 (.57, 1.50) | 156 (.80, 2.42) | 99 | 99 | 95 | 3626 |
  | Gyro-L | 160 (.77, 2.48) | 110 (.57, 1.50) | 138 (.74, 2.15) | 97 | 96 | 94 | 3473 |
  | EXL3 4.17 | 154 (.81, 2.62) | 105 (.60, 1.59) | 134 (.81, 2.42) | 92 | 92 | 90 | 3799 |
  | STQ 4.0 | 144 (.77, 2.46) | 99 (.55, 1.49) | 134 (.79, 2.31) | 91 | 91 | 89 | 3781 |

  EXL3/STQ fit 9957 of 10240 experts in VRAM with two slots (the rest in RAM, hit 99.8%); the others fit entirely.
  Changes from the pass:
  - EXL3/STQ rows kernels (9d3a569cb): an expert has one or two entries a window, 2-4 of the WMMA's 16 columns, and the
    kernels were WMMA-bound.  Each lane sums with `v_dot2` instead.  Before -> after, MTP: EXL3 138/93/123 -> the table,
    STQ 134/92/130; no-spec: EXL3 84/84/82, STQ 85/85/83.  The band-pair kernel is off on gfx11 (its mma rounds
    differently); the mul1 rates 3, 12 and 14 (K2; no pack here) now spill 6-21 VGPRs.
  - EXL3/STQ dequantizer (5f53ab020): rows 128 floats apart put a wave's lanes in one LDS bank; skewed.  Prefill
    3633 -> 3799 and 3640 -> 3781.
  - Gyro: nothing at 5%.  Gyro-M decodes like IQ3.  Its prompt path trails by 8%: the fp16 dequantizer is 60k launches
    of 8 us (4.5% of the prompt's span), the GEMMs on its output as the other packs'.  Gyro-L's grouped kernels cost
    about twice IQ3's expert time under MTP (727 vs 332 ms a 600-token run); only moving the codebook from global
    memory to LDS has been identified, estimated at about 2% for the down kernel.
  - Trap found: `__GFX11__` exists only in HIP's device pass.  Host launch code under `#if defined(__GFX11__)` compiles
    the other branch silently; ask the device for `gcnArchName`.
  Scripts and logs: `~/tmp/llama-ab/basalt-trellis/` (`make-packs.sh`, `run-bench.sh`, `run-prefill.sh`, `prof/`).

- [x] [perf][decode][stq] `band_rows_pair_dyn` (STQ-PAIR1 experts) takes `rows_mma`'s native gfx11 C layout, as
  `band_rows` does (2026-12-23). The pair kernel: 3.51 -> 2.58 ms/token no-spec (64 -> 69.5 t/s, level with EXL3), 2.58
  -> 1.92 with MTP (101 -> 105). `exl3_gpu_parity` passes; the greedy no-spec reply is unchanged.
- [x] [feat][stq][qwen4] Qwen4-35B-A3B-STQ-4.000bpw runs on the 7900 XT (2026-12-23). Three gaps: (1) its HC matrices
  are FP8 only; gfx11 has no FP8 MMA, so they become 8-bit copies at load (`hc8_from_fp8`). (2) int8-row GEMVs of 4+
  columns (MTP windows) ran the tensor-core kernel; now 3 columns a launch. (3) the prompt-path int8 GEMM was TMA +
  mbarrier; `hip_gemm_kernel` in `src/prefill/i8_gemm.cu` (dot4), `i8_gemm_epilogue_test` passes. With `--ple-io ram`
  (the pack was on the HDD: 13 t/s with direct reads), MTP, t/s: code 69, code-25k 106 (prompt 2126), prose 89, two
  requests 139 / 133. EXL3 4.17 for comparison: code 124, code-25k 115 (prompt 3500), two requests 142 / 134.
- [x] [bug][dflash2][serve][qwen4][swift] DFlash2 serve abort, fixed 2026-12-23.  `hipMemset2DAsync` refuses a pitched fill over
  several VMM mappings (as the 2D copy does), so `qsa_state_zero` cleared nothing and the latched "invalid argument" surfaced
  later (dequant launch, window end, or a hung verify window); the shim now redoes a refused fill row by row.  Separately, the
  converter since a42fba1c9 packs the drafter's projections as NVFP4 planes, which AMD has no window GEMM for (segfault in
  `warm_dflash2_commit`): attach with `convert.py --drafter DIR --drafter-q8`; the AMD loader now refuses NVFP4 planes.
  Served `bench.py`, 3 runs, 2 slots, MTP vs DFlash2 (spec 8), tok/s (j2 = combined):

  | model | code j1 | prose j1 | code-25k j1 | code j2 | code-25k j2 |
  |---|---|---|---|---|---|
  | IQ3_XXS | 172 / 143 | 113 / 90 | 115 / 141 | 202 / 184 | 168 / 170 |
  | UD-IQ4_XS | 145 / 123 | 100 / 81 | 132 / 129 | 186 / 177 | 180 / 143 |
  | Heretic Q5_K_M | 136 / 141 | 100 / 92 | 127 / 127 | 163 / 164 | 151 / 137 |
  | EXL3-4.17 | 119 / 92 | 86 / 47 | 104 / 60 | 131 / 84 | 120 / 87 |
  | Swift IQ3_XXS | 99 / 75 | 79 / 56 | 83 / 61 | 113 / 90 | 104 / 73 |

  DFlash2 accepts 38-68% of drafts against MTP's 52-83%: keep MTP.  Not looked into: why EXL3's DFlash2 loses so much more.
- [x] [perf][mtp][serve][qwen4] batch window + 2 slots + speculation at ~30 t/s combined on long prompts, fixed 2026-12-23.
  With `kv-resident` (window < max-context) the draft stores are not viewed in place, so each slot switch copies the sequence's
  draft K/V from its store to the working K/V (`copy_pages`), a strided copy the HIP runtime ran one 2 KB row a dispatch
  (~26k a copy for 26k cells; ~150 ms a window).  `kv_copy_rows` (kv_stream.cu) now does it in one launch on AMD.
  `code-25k -j 2` combined: Q5_K_M 35 -> 165, UD-IQ4_XS 28-31 -> 168, EXL3 29 -> 135 tok/s; drafts accepted as before.
  Not done: viewing the stores in place with a windowed K/V would skip the copy altogether.
- [x] [bug][serve][qwen4] SIGABRT with 2 slots and speculation (IQ3_XXS, UD-IQ4_XS, EXL3-4.17; `Q5_K_M` unaffected), fixed 2026-12-23.
  Batched verify windows exceed 8 rows, which reaches two "wide" paths that never worked on gfx1100: (1) the Q8_0 masked-MMA wide
  GEMV passed its CUDA capability check on HIP and ran an unported body (GPU page fault at 0xdeb51000 = line 129 of
  `native_mmvq_wide_q80.cu`); `launch_q80_wide` now declines on AMD, as the K-quant one does.  (2) EXL3: `q80p_mmvq`'s two-tile
  wide head kernel needs >64 KiB of LDS ("q80p wide: shared-memory opt-in failed"); AMD now always uses the one-tile variant.
  Checked with `bench.py run code-25k|code -j 2` on each pack; the slow 2-slot draft path is a separate item in TODO.md.
- [x] [perf][exl3] re-ported the WMMA-layout accumulator (old d12edbc4) onto upstream's `band_rows` (mul1 and PAIR1, `rows_mma` / `kRowsNativeC` in `exl3_rows.cuh`; `band_rows_pair_dyn` left on the portable mma).  The upstream rebase had dropped it: `exl3_rows_kernel<8,0,8>` 79.9 -> 101.6 us a launch, decode code 119.3 -> 103.0, prose 88.1 -> 72.1 tok/s.  After: code 119.8, prose 85.1 (accept 0.52 vs 0.55); exl3 parity tests pass.
- [x] upstream integration (2026-12-23): rebased the fork (155 commits, no merge commits) onto `upstream/main` 3033a4906; HIP build fixed site by site, `mistral5` decode indexer pinned to explicit roundings, `model_layering` comments; remaining test state in KNOWN_FAILING_TESTS.md.
- [x] move finished items to a DONE.md to keep this file cleaner (or move them to the bottom if that's easier to read?)
- [x] [bug][serve][mtp] `DRAFTS 0 0 0 0 -` on runs that accepted drafts (2026-12-23): not an MTP difference; batch slots kept only counts.  Engine: `BSlot::draft_tally` fed in `slot_window.cpp`, printed as `BDRAFTS <slot> ...` before BDONE; server: the pump stores it by slot, `_bdone_last` sets draft_depth/draft_pos (merged with an earlier solo run's).  Python tests pass (`serve/tests/test_drafts_line.py`, parallel, cancel, restart); engine builds, not run live.
- [x] [warn] fast-path decline wording (2026-12-23): `fastpath_declined` said "slower path runs", wrong for `qsa_prompt_attn_union` on FN (the gated/native kernel runs next); now "the next path runs" (fastpath.hpp, docs/configuration/diagnostics.md).
- [x] [warn][qwen4][startup] `mid_chain: device not covered` boot warning: accepted as is (the sm_90+ persistent GDN kernel cannot run on RDNA3's 64 KiB LDS; see Deferred `mid_chain`).
- [x] [trap] audit of the trap sites (2026-12-23): 291 lines (262 `BASALT_HIP_BODY_UNPORTED()`, 28 raw `__trap()`/`__builtin_trap()`).  Raw ones are in branches HIP never compiles, except `sampler_split.cuh` (k > kSelMax) and `mmq.cuh` (unused specialization): both now use the marker on HIP.  Binary scan (`.hip_fatbin`, vgpr 0): 14 empty kernels left of 4345, all benign (`verify_attn` is `G == 8`-gated on the host, `dense_tc_l2_kernel` is a prefetch hint, `probe_kernel`) except `gdn_gating_proj_kernel` (thread-block cluster, silently empty): its host launchers now exit with a message on AMD and the kernel has the marker.  `__CUDA_ARCH__` guards without an `#else` are helpers whose callers already fail to compile or are intentional no-ops (`pdl_*`, `cp_async_*`).  Not traced: each marker's host-side gate (262 sites).

## K/V formats

- [x] [decision][kv][qwen4] the default `--kv` on AMD (user's call, 2026-12-25): `int8` for Qwen4-35B-A3B and Flash-Next
  in HIP builds (`qwen4exp::kv_formats()`); CUDA builds keep `fp16`, and upstream's `docs/` still describe that.
  `adapter_builtin_test` expects the HIP order and restores upstream's for its docs-table check.  Checked: with no `--kv`
  the IQ3_XXS pack reads the 16.7k bench prompt at 4103 tok/s (the `int8` rate).
- [x] [feat][kv][decode] "avoid the fp16 conversion of the INT8 KV (int8 WMMA on codes)" (2026-12-25): **not done, below the
  bar**; the cost was elsewhere.  Skipping the expand pass altogether (wrong output, timing only) took Qwen4's
  `union_attn` from 1312 to 729 ms over code-25k, but most of that was LDS bank conflicts: the transposed V store had all
  32 lanes of a wave on one bank.  Remapping which lane takes which element (bit-identical) gave 827 ms, so what int8
  WMMA could still save is ~100 ms, ~1.5% of prefill, at a cost in accuracy.  Committed in 52619bd48:
  * Qwen4-35B prefill 3685 -> 3961 tok/s (+7.5%);
  * qwen3.6-27B `prompt_wmma` -22%, `decode_wmma` -23% per call, prefill 711 -> 746 tok/s (+4.4%);
  * greedy text and logprobs identical old vs new (3 prompts each).
  The same remap on Glimmer (-6% in `attn_flash`, ~1% of decode) and Inkling-2 (-3% in `attn_prompt`) was not kept.
  mistral5's `sdsa_attend_wmma.cuh` has the same pattern, ~6% of its prefill, so under 2% to be had: not changed.
  Decode's `verify_attn` is only 3.8% of Qwen4's kernel time.
- [x] [feat][kv][qwen4][swift] "other KV formats for AMD" (2026-12-25): **measured; `int8` wins on quality and speed, no new
  format added.**  The asked-for formats exist: `k8v5` is Q8_0 keys + Q5_1 values, `k8v4` int8 keys + 4-bit values,
  `nvfp4` 4-bit both.  Qwen4-35B IQ3_XXS; KLD against `fp16`, teacher-forced, 16k tokens of 4 texts; speed `code-25k`,
  drafting off, one pass of 2 runs:

  | kv | KLD mean / p99 | top-1 agrees | prompt tok/s | decode tok/s |
  |----|----------------|--------------|--------------|--------------|
  | fp16 | - | - | 2990 | 91 |
  | int8 | 0.0076 / 0.064 | 95.7% | 4150 | 95 |
  | k8v5 | 0.0086 / 0.067 | 95.5% | 1790 | 89 |
  | k8v4 (no `kv-resident`) | 0.0113 / 0.085 | 94.9% | 1520 (int8: 3780) | 90 (int8: 96) |
  | nvfp4 | 0.0158 / 0.124 | 93.8% | 2440 | 95 |

  `fp16` runs other kernels on the prompt path (the FP32 one), so part of each KLD is kernel rounding.
  Tools: `~/tmp/llama-ab/basalt-kv/` (`kld/kld.py`, `speed.sh`).
- [x] [bug][kv][qwen4] `--kv fp16`, the documented default, did not load on AMD (found 2026-12-25 by the above): the decode
  chunk kernel asked for over 64 KiB of LDS ("qsa_dec_attn: shared-memory opt-in failed"), and past that the prompt's
  union kernel faulted.  Values are now read from the pool on AMD, and the FP16 union route is declined.

## Prefill

- [x] Swift (Qwen3.8 Flash-Next) prefill items, 2026-12-24.  Profile: served, cold 26277-token `code-25k`, rocprofv3 kernel +
  memory-copy trace (scripts `~/tmp/llama-ab/basalt-swiftpre/`).  GPU time: MMQ ~31% (tuned just before), BF16 GEMM
  (`gemm16`) ~23% (closed earlier), GDN chunk 17%, attention 7-11%, the flash-only gated-residual / combine kernels ~8%.
  * GDN chunk, HV=48 (5ddccb8ce): one wave a block meant 384 blocks, ~290 resident, so a second round; each block also
    re-read the packet.  Four waves a block share the staging: kernel 1.96 -> 0.66 s, served prefill 2355 -> 2440 tok/s.
    Qwen4 (3900 -> 3910) and Qwen3.8-27B (~700) unchanged.  The kernel still spills (228 B); at 6% of prefill, left.
  * "flash variants run ~3x the a3b ones": not so.  Those were per-call figures, and a FN call covers twice the tokens of a
    Qwen4 one.  Per element (same prompt, same trace method): `hc_read` 1.33x Qwen4's, `gr_up_mix` 1.15x,
    `moe_combine` ~1.0x.  Closing the gap would save ~0.13 s of 11 s (1%): not pursued.
  * expert streaming: not a bottleneck.  Inside the prefill itself the GPU is 95% busy, host-to-device copies are 1.7 s of
    copy-engine time and only 38 ms (0.3%) of it is not under a running kernel.

- [x] MMQ (`mul_mat_q`, src/prefill/mmq) on gfx11, 2026-12-24 (commits aef2e1e6c, a8f3955de; also covers the "MMQ on Swift's
  mixed i-quants" item).  All bit-identical to the old kernels (`mmqbench --hash` on types 6/7/8/10/11/12/13/14/16/17/18/20/21/22/23/
  39/40/42; 5 MMQ ctests; greedy replies identical on qwen4 IQ3, qwen35 and inkling2).
  * Q2_K had no WMMA kernel and ran the emulated m16n8 path: `vec_dot_q2_K_q8_1_wmma_gfx11`, 44.4 -> 4.6 ms on a
    5120x2816x4096 product (16-expert MoE 5.8 -> 0.5 ms).  J is capped at 64 for Q2_K (80 and up spill).
  * a J that is not a multiple of 16 also took the emulated path (2-4x slower): the J pick skips it now.  Launches of 20-40
    tokens and small MoE launches of every type are 1.6-4x faster.
  * one `ds_load_b128` per WMMA operand instead of `2addr` pairs: 4-13% on dense products.
  * served `code-25k` prefill, cold, alternating against the previous binary: qwen35 27B IQ4_XS 660/641 -> 686/679 tok/s
    (+4-6%), inkling2 2119-2133 -> 2159 (+1.5%),
    qwen4 IQ3_XXS 3874-3887 -> 3900-3907 (+0.7%).
  * Rejected: llama.cpp's RDNA3 shape (128 threads, I=64; slower except NVFP4 MoE), a vector copy of the activation tile
    into LDS (dense slower), folding Q2_K's minima pass into the main loop (slower).  llama.cpp's Q2_K loader requantizes to
    Q8_0 (approximate), so it was not taken.  Strata's own int8
    expert kernels are dp4a ones for RDNA2 (`i8_expert_rule.hpp`), nothing to borrow for gfx11.

- [x] `union_attn_kernel_wmma` (qsa_prompt_union_tile.cuh, int8 pool, GATE/BF variants): 127 -> 37 ms (3172 -> 918 us a call), prefill
  ~1885 tok/s, GPU 927 ms.  Native 16x16x16 F16 WMMA: QK^T with the decoded K tile as A and the resident queries as B, PV with V
  decoded transposed; 32-key stages (queries stay in LDS).  `BASALT_UNION_EMU=1` selects the old kernel.  Not bit-identical (softmax
  order): vs the old kernel on the 2048-token prompt mean|dlogit| 0.30, same top-1 on all 9 rows, and the 8 generated tokens match the
  CUDA build.  Further: P goes through 32 shuffles a 32-key tile and scores through 16 - an LDS round trip may be cheaper.

- [x] `gdn_chunk_kernel_wmma` (gdn_prompt.cu) - done: 112 ms -> 38 ms (BASALT_GDN_FMA=1 = the old FP32 kernel).  Further: a wave per
  16-column tile is serial over chunks (~313 us a call); splitting the keys over waves would add parallelism.

- [x] Q8 gemm `gemm_amd_wmma_kernel<TM, TN>` (q8_gemm.cu): picks 128x128 / 64x128 / 64x64 tiles so the card fills (a 512-token chunk over a
  2048-row weight was 64 blocks on 84 CUs): 76 -> 67 ms, bit-identical.  It is at ~14% of the int8 peak, for the same reason as MMQ: the
  per-element scale epilogue (cvt + mul + fma per accumulator per 32-K block) costs about as much as the two WMMAs it follows.

- [x] memset fills: not a prefill cost - the 43 ms were two 21 ms start-up zeroings of the expert cache (cache_size.cpp / cache_fill.cpp);
  the 140 fills during prefill total ~1 ms.

## Decode

- [x] [perf][decode][stq] STQ PAIR1 experts back to their 2026-12-24 speed on gfx11 (2026-12-30).  Two causes from the
  upstream merge.  (1) `launch_pair_dev` took `exl3_pair_bands_v8_dev_kernel` (mma) without `rows_use_dot2()`.  (2) The
  static W18 cases inlined into the PAIR1 rows kernels made them spill (65 VGPRs, 19 SGPRs, scratch 264 B; 20 us a
  call against 10 for the EXL3 rows kernel), W18 experts or not.  Both rows kernels are now templated on W18 (spill-free
  without); `exl3_expert_desc_pair1` notes any W18 rate for the device-planned launch, the host-planned one reads its
  buckets.  `same-stq`, t/s at start -> now (12-24): no drafting code 72.5 -> 91.0 (91.2), prose 71.8 -> 89.8 (91.1),
  code-25k 70.5 -> 88.7 (89.0); MTP 113 -> 141 (144), 82 -> 106 (99), 102 -> 129 (134).  `exl3_gpu_parity`,
  `exl3_band_pair_parity`, `exl3_rows_parity` pass now (their `v8_dev` cases were cause 1); `exl3_mul1_bp_parity`,
  `dec_moe_parity_a3b_exl3`, `expert_layout_test` pass.  The W18 variants still spill (no W18 pack here).

- [x] [perf][decode][exl3] EXL3 mul1 experts (2, 3, 3.5, 4 bpw rates 6/7/8) back on the dot-product rows kernel on
  gfx11 (2026-12-30).  The 2026-12-28 upstream merge sent them to `exl3_mul1_bands_kernel` (mma) with no gfx11 check,
  past the `v_dot2` rows kernels of 9d3a569cb.  `launch_rows_w` now takes the band-pair kernel only where
  `!rows_use_dot2()`.  Swift-Qwen4 v3 4.08 bpw (Q6_K dense), int8 KV, t/s before -> after, median of 3: no drafting
  code 76 -> 94, prose 76 -> 94, prose-25k 74 -> 92, code-25k 31 -> 92; MTP spec 3 (similar acceptance) 118 -> 148,
  90 -> 108, 87 -> 102, 109 -> 133.  The old binary's undrafted code-25k was unsteady (75 once, then 22-42, not
  explained), so read the other rows.  `exl3_gpu_parity` / `exl3_rows_parity` fail the same `v8_dev` lines before and
  after; `exl3_mul1_bp_parity` passes; plain greedy is bit-identical across runs.  Drafted against plain differs from
  token 0 both before and after (open).  No KLD run (hi+lo activations and fp32 sums unchanged).

- [x] [bug][glimmer] The pack tests failing on 20 GB (2026-12-29): none was an engine bug.
  `museglimmer_draft`: the hardcoded draft ids and confidences are the NVFP4 drafter's, and a Q4_K pack's 17-64 row
  lookup windows take the prompt kernels (bits equal with `lo_q` kept and MMQ / PROMPT16 / WMMA off; otherwise up to
  0.8 in a logit, same top token).  llama.cpp on the same target and drafter takes 71.8% of 1920 greedy tokens from
  drafts, basalt 78.2% (15 prompts, 15 drafts a block).  `museglimmer_skip_resume`: a Q4_K pack reads prompts in
  1024-row windows, not 4096-row chunks; its resumed-read checks then pass.  Both tests now expect this for Q4_K and
  pass.  `museglimmer_batch_draft`: its eight drafted slots do not fit the card (KNOWN_FAILING_TESTS.md).

- [x] [glimmer] GSQ-RCO pack made, running and faster (2026-12-29).  Pack:
  `/var/mnt/3TB-D/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S-dflash.basalt` (16.8 GiB; the IQ3_S Abliterated GGUF plus
  meta-models' Q4_K DFlash), config `configs/basalt-glimmer-gsq.json`.  The GGUF mixes IQ1-IQ4, Q2_K, Q3_K, Q8_0 and a
  BF16 embedding, so the converter and `q4_mat` now take those.  Greedy output matches llama.cpp on the same GGUF as
  closely as the Q4_K pack matches it (9 and 10 of 15 prompts leave it at a near-tie within 48 tokens).

- [x] [perf][decode][glimmer] Strata's `k_hip_wmma_q256` ported (`native_mmvq_hip_q256.cu`, `native_wmma_window`): one
  WMMA window kernel for Q2_K, Q3_K, Q5_K, Q6_K, IQ1, IQ2, IQ3 and IQ4_XS, from 3 columns up; `BASALT_GGUF_WMMA=0`
  turns it off.  Served, 1 slot, `spec 12`, decode tok/s over 3 samples (`code` / `prose` / `code-25k`): GSQ-RCO
  38 / 27 / 40 -> 62 / 51 / 65 (`spec 16` 67 / 47 / 83; Q4_K 82 / 57 / 70).  Undrafted it was already 35, level with
  llama.cpp: the matrix-vector kernels take 8 columns a launch, so the cost grew with the draft width.
  `gguf_wmma_test`: every type within 1e-6 of ggml's dequantizer on the CPU.  Two things in Strata's kernel differ
  here: the offset terms (Q5_K, IQ1_S) took the block's stored activation sum, off by up to 5e-3 against basalt's
  exact byte sum; and split-K (n_in >= 6144) is kept for `ffn_down`, which has too few workgroups without it.  The
  existing IQ2 / IQ3 matrix-vector kernels sit at 1e-5 to 4e-5 from the CPU, the new one at 5e-7.
  Not bit-identical between the two kernels: a batched or undrafted reply can differ from a drafted one, as with Q4_K.

- [x] [feat][fmt][qwen4] IQ2_XXS / IQ2_S / IQ4_NL / IQ3_XXS experts measured (2026-12-24, VAL-APEX-NanoPlus-V3 GGUF as
  a thin pack, weights on the SSD).  It did not load: mixed gate/up types (IQ2_S gate + IQ2_XXS up) had grouped kernels
  for 2560-wide layers only; 67f9ed091 adds 2048.  Served, int8 KV: code ~182 tok/s drafted (accept 0.74) / 107
  undrafted, prose ~127 / 107, code-25k ~180 / 103, prompt ~3800; greedy drafted text = undrafted.  On the 3TB-D HDD
  the load does not finish in minutes (the n-gram table is read at random): copy such a GGUF to an SSD first.

- [x] [correctness][exl3][qwen4] KLD of EXL3 4.17 against IQ4_XS (2026-12-24).  Reference: Q8_0 experts grafted onto the
  IQ3 base's dense (BF16 dense does not load); 15996 rows of doc / C++ / Python / notes text, reference ppl 6.216.
  Forced-score KLD to the reference (nats), lower is better:

  | pack | mean | median | p99 | top-1 agree | ppl |
  |---|---|---|---|---|---|
  | UD-IQ4_XS-mtp (shipping) | 0.0348 | 0.0158 | 0.286 | 0.916 | 6.397 |
  | EXL3-4.17-mtp (shipping) | 0.0327 | 0.0156 | 0.271 | 0.915 | 6.372 |
  | same-base IQ3_XXS | 0.0355 | 0.0176 | 0.269 | 0.910 | 6.268 |
  | same-base IQ4_XS | 0.0172 | 0.0083 | 0.134 | 0.939 | 6.227 |
  | same-base EXL3 | 0.0158 | 0.0074 | 0.126 | 0.940 | 6.227 |
  | same-base STQ | 0.0147 | 0.0068 | 0.122 | 0.945 | 6.222 |
  | same-base Gyro-M | 0.0898 | 0.0447 | 0.711 | 0.863 | 6.448 |
  | same-base Gyro-L | 0.0269 | 0.0131 | 0.216 | 0.924 | 6.213 |

  The `same-*` packs share the reference's dense, so they compare experts alone: EXL3 4.17 is a little closer than
  IQ4_XS (and STQ a little closer still).  The shipping packs' rows include their own dense weights.  The test stream
  `data/bench/prefill.ids` is not Qwen text (p99 7-10 nats) and was left out.

- [x] [perf][decode][qwen4] sm_80 mma "wide" GEMV kernels for multi-row windows (2026-12-24): closed, not ported.  Both
  drafted-decode profiles say the multi-column dp4a fallbacks are no visible gap: the spec-3 window profile below
  (Q8_0 dense 1.34x and experts 1.56x for 3 columns; Strata's multi-column Q6_K is no faster) and the Strata comparison
  earlier the same day (every family within 0.25 ms/token; a Strata-style multi-column Q6_K kernel ~3%).

- [x] [perf][decode][glimmer][kv] Tree windows on the flash attention kernel (2026-12-24, ee9aec663).  Drafted decode's
  tree windows still ran `attn_mma_kernel` (one row a block); on a 25k prompt it was 43% of decode kernel time (800 us a
  call), not the 7-8% measured on short ones.  `attn_flash_kernel` now takes them: stages reaching the window's keys (or
  read only partly by a row) are staged and read row by row with other keys zeroed, so a tree row has the bits of the
  one-row window over its path (`museglimmer_attn_parity`, new tree cases against an FP64 reference and that window).
  Served, `spec 12`, INT8, old/new/(spec 0)/new/old, compared at equal acceptance: code-25k 33.5 -> 50 tok/s at 0.18
  (+50%; 62 at 0.24), code +6%, prose +8%.  Plain (`spec 0`) paths are unchanged.
  Drafted greedy replies still differ from `spec 0` (they did before too): mostly the Q4_K WMMA matvec taken from 3
  columns; with `BASALT_Q4K_WMMA=0` two of three replies match exactly, but drafted speed falls to 14-25 tok/s, so a
  width-free product is not an option there.  The third reply's cause was not traced.
  Also tried (2026-12-24, reverted): the WMMA kernel at every width past 512 rows, 1 column included.  Spec 0 drops
  31.6 -> 26.0 tok/s (-18%), and two of three drafted replies still differ from spec 0, only later (character 792 and
  1178 instead of 74 and 506).  Not worth it; drafted and undrafted Glimmer replies stay different.
- [x] [feat][glimmer][fmt] Muse Glimmer 1.5 from the Q4_K GGUF (status item, closed 2026-12-24): logits vs llama.cpp
  (KLD 5.8e-4 / 6e-5), DFlash 2 from `dspark/gguf`, WMMA Q4_K kernels, MMQ prompt windows, flash attention; plan and
  notes in `glimmer-q4k-plan.md` / `plan-glimmer-perf.md`.  `--kv nvfp4` runs (parity and recall, items above).  Added:
  a converter unit test (`tools/convert/test_convert_museglimmer_gguf.py`, 5ba2036e1) and STQ packs refused at load
  instead of on their first prompt (f33cdef4b).  Left: the Deferred Glimmer items in TODO.md.

- [x] [correctness][hip][mistral5] decode windows are bitwise invariant to their row count; `--diag-batch-check` passes
  (2026-12-24).  One cause: NemoChonk's Q4_K matrices, which `native_mmvq` runs on the WMMA kernel from 3 columns when
  `n_out` > 512, with another summation order (73-80% of outputs differ; `mmvq_multi_parity` only used 512 rows out, so it
  passed).  mistral5's window products (`mx8`, the latent projections) now call `native_mmvq_width_free`, except in a
  window with no head (a short prompt chunk, which keeps the WMMA kernel: 16 rows read ~10% faster with it).  Q3_K, Q5_K
  and Q6_K were already width-free.  `mmvq_multi_parity` got mistral5-shaped cases (all pass).  Verified: per-op and
  per-block row hashes of `--spec 0` and `--spec 4` match (14916 block rows, 40 positions' logits), and
  `--diag-batch-check` passes with 2 slots (288 windows) and 4 (672).  Served NemoChonk, old/new alternated, median of 6:
  code 122.0 -> 121.6, prose 110.8 -> 109.1 tok/s (acceptance varies, noise), 25k prompt and 184-token prompts unchanged.
  Expert placement still changes the bits (CPU and GPU experts round differently), so compare with `--diag-tier-frozen`.
  Also seen: the collapsed-huge-page RAM tier (68e3a074c) loads and serves fine on mistral5 (29 spans, same speeds).
  Method: `~/tmp/llama-ab/basalt-m5/` (`trace.sh`, `cmp.py`, `cmpop.py`, `bc.sh`, `bench.sh`).
- [x] [feat][mistral5][mxfp8] Carnelian v2026.12.6 (2026-12-24, release notes only): nothing to port as is.  Its gains are
  `NCX_*` switches of its Strata-based `strata-nemochonk` engine on a 7900 XTX (+9% decode by default; up to +62% with
  opt-in, not bit-exact kernels: GDP/WY fused, WMMA attention and wave32 BF16 WMMA prefill).  Basalt's sparse attention and
  window GEMMs are already native WMMA; the one related cost left in basalt's prefill is the GDP scan (Deferred).
- [x] [perf][decode][qwen4] Re-profile against Strata, and the K-quant weight unpack (2026-12-24, IQ3_XXS pack, 7900 XT).
  Covers the items "other Strata deltas", "fewer/larger small_q80 launches", "Q6K decode" and "emulated m16n8 MMA helpers".
  * Profiling trap: basalt runs two streams, so summed kernel durations overcount (512-row Q8_0 calls read 6.2 us summed,
    3.3 us when nothing overlaps).  Split overlapped time between the kernels running (`~/tmp/llama-ab/basalt-q4dec/an.py`).
  * Plain decode, ms a token, basalt / Strata (trace of 2026-12-16): busy 9.0 / 9.4, Q8_0 dense 1.47 / 1.41, hc8 1.51 /
    1.54, experts 1.40 / 1.44, bf16 0.38 / 0.42, GDN 0.75 / 0.65, Q6_K 1.97 / 1.75.  The old deltas are gone; what is left
    is under 5%.  Q6_K single-column runs at 630-670 GB/s (bandwidth bound), so nothing to port there.
  * Fixed: Q6_K (and Q3_K) unpacked weights through the HIP shim's `__vsubss4`, a per-byte loop.  `vsub4_nosat`
    (`dp4a.hpp`, three integer ops, exact where no byte can saturate) replaces it in every decode kernel that did
    (`241f0fef9`).  us a launch: LM head 2 / 3 / 4 columns 799 / 936 / 978 -> 692 / 734 / 885, qkv 4 columns 38.1 -> 34.6,
    one column 27.3 -> 25.9.  Row logit hashes are bit-identical at spec 2 and 4.  Served, medians of 4-6, spec 4: code
    186 -> 185, prose 120 -> 124, code-25k 163 -> 173 (accepted 0.75 -> 0.79, so part is draft luck); spec 0: 98 / 98 / 95
    unchanged.  The same change in the MMQ prefill tile loads gained 1-4% on the kernel alone (bit-identical), under 1%
    served: not applied.  A single 32-bit unaligned load in place of `load_int_b2`'s two 16-bit ones changed nothing
    (the compiler already merges them).
  * Not done, under 5%: Strata's one-wave-a-row Q6_K for drafted multi-column products (~3% drafted); `small_q80`
    launches (at parity).  Emulated MMAs in qwen4 decode are only the drafter's `draft_attn_chunk` (0.7% of drafted
    kernel time); fp16 KV attention (not a served default) still uses them.

- [x] [dense][perf][qwen27] Drafters' Q8_0 products on a native gfx11 WMMA window GEMM (2026-12-24, `window_gemm_gfx11.cuh`).
  Profile of drafted code first: the emulated window GEMM (`wgemm_kernel<3,..>`) was 21% of GPU time, the drafters' attention
  (`decode_mma_kernel`) 0.6%, so the attention got no gfx11 form.  Microbench, us at T=8/16: qkv 263/382 -> 134/104, gate+up
  1151/1643 -> 428/568, down 641/889 -> 246/220.  Served qwen35 + DFlash2, medians of 4: code 66 -> 74.5 tok/s, prose
  40 -> 46, code-25k 41 -> 49, acceptance in the same range.  Prefetching the next chunk's activations with its weights was
  what mattered.  `BASALT_WGEMM_EMU=1` keeps the old kernels.  Every other Q8_0 / BF16 window product takes them too.
  Swift (qwen4exp) with DFlash2, code, median of 3: 73.1 -> 78.3 tok/s (accepted 0.51 -> 0.54).
  Re-profiled drafted code: the drafter pass is ~3.6 ms a window (window GEMM 888 of 8632 ms busy, attention 69), so the
  ~22 ms CLI figure is gone and it is no longer a target; ~65% of busy time is the target's verify matrix-vector products.
- [x] [dense][qwen27] Drafting no longer changes greedy replies (2026-12-24): `spec 0`, `7` and `8` give the same text and
  logprobs (3 prompts, 200 tokens; before, all 3 texts differed).  Three separate width dependences:
  * `decode_wmma_kernel` P V: the fp16 WMMA is 1 ulp off where a zero meets a nonzero in *either* operand
    (~/tmp/llama-ab/basalt-q27left/det/wmma_sym.hip), and which later cells are loaded depends on the window.  A row now
    takes WMMA only for the 16-cell groups it sees whole and the VALU for the group it ends in.  New check in
    `gqa_window_parity` (old kernel: 32 of 85 rows differ).
  * GDN: the one-row path's state comes from the commit (`gdn_commit.cu`), a window's from the recurrence's registers, and
    clang fused their multiply-adds differently: `fp contract(off)` in `gdn_commit.cu` and `gdn_window.cu` (also qwen4exp's).
    Speed on Qwen4-35B-A3B IQ3_XXS with and without the two pragmas (A/B/B/A): code 186 / 188, prose 124 / 123, code-25k
    153 / 164 with acceptance 0.71 / 0.75 (the same at equal acceptance): no measurable cost.
  * Q4_K target matrices: `native_mmvq` takes a WMMA kernel from 3 columns, with another summation order: the dense engine
    calls `native_q4_k_mmvq` itself.
  Served speed, A/B/B/A medians of 4: code 73.5 = 73.5, prose 47.5 / 47.8, code-25k 48.0 / 47.3 (noise).
  How it was found: a temporary per-layer, per-row hash of the residual and intermediates in `window_body`, compared by
  position between `spec 0` and `spec 7` (the engine log appends across runs: truncate it first).
- [x] [correctness][dense][qwen27] Drafted greedy replies are bit-identical to `spec 0` again (2026-12-25).  Cause: MMQ.
  A window of up to 8 rows ran the GGUF-quant matrices on the matrix-vector kernels, a wider one (the block drafter verifies
  up to 16) on MMQ, which sums in another order: at layer 0, with identical normed input, `qkv` and `z` differed in every
  row of a window of 10+ and in none of one up to 8.  Not stale data: two drafted runs differed only because their widths
  did.  Now every window runs the matrix-vector kernels, 8 columns a call (`mmq_run`, src/dense/forward_ops.hpp); prompt
  chunks are unchanged.  Verified: per-layer row hashes equal `spec 0`'s in all 800 compared rows, and `det2.sh` gives 0
  logprob difference on 4 prompts (drafted vs `spec 0`, and drafted twice).  No measurable cost (A/B/B/A at temp 0, 3 runs
  a prompt an arm): ms a round old/new code 66.1 / 66.7, prose 52.9 / 52.9, code-25k 75.3 / 73.8; tok/s code 73.6 / 75.1,
  prose 49.2 / 49.2, code-25k 52.5 / 51.8 (tokens a round old/new: code 4.86 / 5.01, prose 2.60 / 2.60, code-25k 3.95 / 3.82;
  accepted drafts: code 3832/5348 / 3846/4919, prose 2961/5553 / 2957/5561, code-25k 3590/5426 / 3553/5297).  At temp 1.0 the
  tok/s differed by up to 8% either way with the draft depth; ms a round did not.
- [x] [perf][glimmer][decode] Decode-side: unfused forward and 2-column verify (2026-12-24).  Profiled served Q4_K, int8 KV.
  * Plain decode: 86% of kernel time is the Q4_K matvec at ~590 GB/s (~15 GB of weights a token), bandwidth-bound.  The
    separate quantize / SwiGLU / widen kernels are 1.2% of kernel time, so fusing them was not done (~1000 launches a
    token; the gaps between kernels are ~2.5 ms a token unprofiled, and fusion would remove a fifth of the launches at most).
  * 2-column verify: dp4a is the right kernel there.  The WMMA kernel at 2 columns is faster only on gate/up (19968 rows:
    144 vs 170 us) and slower on every other product.
  * Drafted decode was 82% `native_q4k_wmma_kernel`, at 55-60% of the one-column kernel's bytes/s.  A third of a call was the
    activations: every wave read its column's Q8_1 blocks from global memory for every weight block and summed their bytes
    again.  Now two waves of a 32-row CTA stage a block's activations of the 16 columns in LDS once.  Per call at 13
    columns: gate/up 208 -> 161 us, down 222 -> 173, q/g 52 -> 46.  Also: products of <= 512 rows (k, v) at <= 16 columns
    now take the one-column kernels (7 vs 21 us at 3-8 columns).  Summation order changed, so not bitwise the old kernel
    (error against the one-column kernel <= 1.4e-6 of a column's max, was 4e-7); greedy replies (2 prompts, 300 tokens)
    are the same text.
  * Served, `spec 12`, old/new/new/old, tok/s: code 74 -> 81, prose 40 -> 51, code-25k 37 -> 43 (acceptance 0.35/0.33,
    0.16/0.17, 0.26/0.26).  `q4k_wmma_test` and `museglimmer_attn_parity` pass; the other Glimmer tests fail as listed in
    KNOWN_FAILING_TESTS.md.
  * Left: tree-window attention (see Deferred).
- [x] [perf][decode][qwen4] Fusing MoE gate/up + SwiGLU + q8_1 into one launch (Strata's `native_gu_fused_kernel`):
  not ported, under 1% (checked 2026-12-24).  The "~32 us a launch" premise was stale (an MTP-window average).
  Profiles from 2026-12-24 (IQ3_XXS pack, 7900 XT), one token a launch, against Strata's trace of the same model:

  | us a launch | basalt | Strata |
  |---|---|---|
  | gate/up IQ3_XXS + SwiGLU | 18.3 + 1.8 | 20.0 (fused) |
  | gate/up IQ3_S + SwiGLU | 21.4 + 1.8 | 22.1 (fused) |
  | down IQ3_S | 13.2 (`native_down_sub16`) | 14.4 (`native_down_lds`, staged codebook) |

  What fusing would remove is the `swiglu_q8_1_entries` launch (SwiGLU and q8_1 already share it): 40 a token, 48 ms of
  5.71 s kernel busy without drafting (0.85%), 0.5% with MTP.  The gate/up kernel already stages the codebook grid, and
  the down kernel is ahead of Strata's staged one, so staging codebooks there has nothing to close.  Staging activations
  (`native_gu_multi_sx_kernel`, off by `g_gu_stage`) was not tried: a group is one entry without drafting, and with it
  `gu_multi` already decodes each weight part once per `GRP_NC` entries.

- [x] hc8_down (AMD form) ran the four streams one after another in one 256-thread block; now one 1024-thread block, a 256-thread group a stream
  (bit-identical row hashes): 13.5 -> 10.5 us, plain decode 78.6 -> 80.2 tok/s.  Still latency bound (bandwidth floor ~3 us).

- [x] MoE down for 16-call rows (IQ3_S / IQ4_XS at n_ff 512): `native_down_sub16_kernel` (iq_kernels_down.cuh, AMD-only dispatch in launch_down): the 32-lane
  generic path left lanes 16..31 idle; now 16 lanes a row, 2 rows a warp, 64 rows a block, the group's activations in LDS.  Bit-identical row hashes;
  down<21> 33 -> 20 us, down<23> 25 -> 21.5 us; plain decode 80.2 -> 82.8 tok/s.  Strata's native_down_lds is ~14.5 us: the rest is its staged
  codebook (Split<21>::load<STAGE_GRID> takes the grid + sign masks from LDS: `(g ^ m) + (m & 0x01010101)`; basalt's Split<21> ignores STAGE_GRID).

- [x] shim `__vcmpne4` / `__vcmpeq4` / `__vsub4` as SWAR (exact: 524M random pairs checked on the GPU, row hashes identical): NO decode gain (82.6-83.5 either
  way), kept because it is exact and cheaper.  Like `__vsubss4`: these kernels are bound by memory access / structure, not byte-SIMD ALU.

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

- [x] Other quants (2026-12-16): UD-IQ4_XS (IQ4_XS gate/up, Q4_K down) and Heretic Q5_K_M (Q5_K gate/up, Q6_K or Q5_K down) packs, `configs/`. Both logged "device-planned MoE tail is off: an expert format the kernels do not cover" (host-planned path: ~480 more launches/token, ~2 ms/token more idle than IQ3 in rocprof). Fix: Q4_K (12) added to DM_D_FMTS, pairs (23,12) and (13,13) to DM_PAIRS (dec_moe_experts.cuh); the warning is gone. UNCOMMITTED. IQ4_XS: row hashes identical, served speed unchanged (spec 3 ~145-150 either way). Heretic: served +8-9% at spec 0 (~87 -> ~96), +12-20% at spec 3 (~134 -> ~154), BUT its logits change (mean |dlogit| 0.24, max 1.7 over the top-5 of 41 positions, same top-1 at all 41; both builds repeat exactly). Cause (strong evidence, not isolated): the numbers only move when experts live in RAM (IQ4_XS is bit-identical with ~0 RAM experts, differs with `--vram-reserve-mib 5000` = 24% in RAM). Heretic 60-token kernel counts, old -> new: fetch_blobs 1280 -> 0, doorbell_publish_res 1280 -> 0, native_gu_multi<13> 2560 -> 1280, native_down_multi 1280 -> 640, dm_combine4 0 -> 1280: the host-planned path fetched each missed expert into VRAM and ran a second grouped GPU pass; the tail runs only resident experts on the GPU and combines the experts it computes elsewhere (CPU pool dots, other rounding), which is also where the speedup comes from. Not a Q5_K kernel bug. Not run: dec_moe_parity (hangs on layer 0 under HIP, its host-ring harness; needs `#define cudaLaunchHostFunc hipLaunchHostFunc` in the shim to even build; --a3b-kq could take (23,12) and (13,13) in its fmt table).

- [x] Strata comparison on the other quants (2026-12-16, served, 600 tokens, temp 1.0/top_p 0.95/top_k 20, median of 5 after dropping the first; Strata = its terminal configs, MTP spec 3 and `qwen4_mtp_mode off`; basalt = `configs/`, the -mtp pack at spec 3 and spec 0): basalt is AHEAD everywhere, so nothing to port from Strata for these quants. code/prose tok/s, IQ4_XS: spec 3 Strata 140/100, basalt 161/116; no spec 84/84 vs 93/93. Heretic Q5_K_M (with the tail change above): spec 3 115/87 vs 157/116; no spec 83/82 vs 98/96. Draft acceptance on code matches (0.81-0.82 vs 0.82, Heretic 0.82 vs 0.79); on prose basalt accepts less (0.57-0.58 vs 0.67-0.68) and is still faster. Caveats: basalt's no-spec rows use the MTP pack at spec 0 (a plain pack is faster, none built for these quants); Strata's no-MTP mode still logs draft acceptance 0.13-0.29 (something else drafts, not checked). Per-launch kernels: Q5_K mmvq and Q6_K equal to Strata (IQ4_XS Q5_K 0.95 vs 0.93 ms/token, Q6_K 0.62 vs 0.60; Heretic Q5_K 1.47 vs 1.45). Strata's "UD-Q5_K_XL" trunk GGUF is the Heretic Q5_K_M trunk (741 shared tensors identical in type and shape); renamed to `Qwen4-35B-A3B-UD-Q5_K_XL-heretic-strata.gguf`. Kernel-time gaps left on IQ4_XS (Strata ahead by ~1.2 ms/token in the trace, invisible end to end): MoE gate/up+down 0.25, Q8_0 dense 0.3, bf16 mmvf 0.19.

- [x] Achieved bandwidth per quant family on the 7900 XT (decode kernels, bytes from GGUF shapes, 8 experts a token, hc tensors counted as 8-bit; peak ~800 GB/s): Q6_K dense 585-670 GB/s, Q5_K dense 450-545, Q8_0 dense ~410, MoE gate/up 390-490, MoE down 280-340, hc8 ~250 and bf16 are latency-bound (small bytes). Dense K-quants are near the limit; the headroom is Q8_0 dense and the MoE kernels (down especially), which every quant uses.

- [x] Architecture-gate audit (2026-12-16, by reading code + the built binary, no CUDA trace): 105 `__CUDA_ARCH__` gates. Method for later: `objcopy -O binary --only-section=.hip_fatbin bin/basalt fat.bin`, split on `__CLANG_OFFLOAD_BUNDLE__`, `clang-offload-bundler --unbundle --targets=hip-amdgcn-amd-amdhsa--gfx1100`, `llvm-readelf --notes` -> per-kernel vgpr/spill/scratch/LDS; join with a rocprof stats csv by demangled name. Result: 4006 kernels, 442 EMPTY (vgpr 0: the sm_80+/sm_90+ bodies), none of them launched in decode on IQ3/IQ4_XS/Q5_K_M (spec 0), so the stale-output bug class (native_q80_mma) is not present on those paths; decode kernels with scratch/spill are 1.1-1.3% of time (verify_attn_merge 160 B, sampler_sort, block_topk) - no spill problem like the upstream gfx1201 port found; hot kernels use 12-62 VGPRs (full occupancy), only verify_attn (210) and the GDN kernels (160-180) are register heavy. Not covered: prompt path, other flags, spec windows.
  The CUDA-only paths this found are separate items below, each with why it is deferred.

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

## MTP drafter

- [x] [correctness][mtp][qwen4] A reused slot drafted very slightly differently (2026-12-24).  One drafter K/V cell was
  never written: the first decode window after a prompt read asks for no draft, so the prompt's last row (cell 42 of a
  43-token prompt) went to no store and kept what the slot's previous request had there (first draft 0.9427 after the same
  prompt, 0.9436 after another).  `solo_window` now hands an undrafted solo window's rows to the drafter before the
  next window replaces them (also covers later rounds that do not draft); A A A B A now gives 0.9448 every time.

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

## Flash-Next (Qwen3.8) prefill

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

## DeepSeek V4.1 Flash (deepseek41)

- [x] [perf][prefill][dsv4] "Prefill FFN time (13-50 s for the same 16384 chunk)" and the ffn run-to-run swing (2026-12-24): **KFD queue eviction**, not
  the NVMe, memory pressure or VRAM/GTT eviction.  The RAM expert tier (59 GiB, 40 `cudaHostRegister` spans) is userptr memory on amdgpu: not
  pinned, so each page compaction moves stops every queue of the process until the range is mapped again.  Seen as
  `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`: 60-110 s out of a 3-5 request run in bad states (1-10 s in quiet ones), with single copy or
  kernel groups taking up to 7 s (normal max ~0.3 s); it moved with `pgmigrate_success`.  Fix (`pin_ram_spans`, HIP only): collapse the spans onto 2 MiB
  pages before registering (compaction skips them); they were ~90% huge because the hint is budgeted during the fill.  Under a compaction
  stressor (8 GiB with every other page freed + 4 GiB hugepage churn) code-25k prefill 320-345 -> 487-535 t/s, evicted 109 -> 67 s; unstressed
  565-620 t/s with ~2 s evicted while serving.  Costs 12-16 s at load.  The rest of the stressed eviction is base pages outside the hinted part
  of the tier (huge allocations fail under the stressor) and the small `hipHostMalloc` staging buffers.
  Tried: no registration at all (1.3 s evicted, steady, but ~3 s more ffn per 16k chunk from staged pageable copies); a GTT-backed tier
  (`HSA_SVM_FOR_PAGED_MEM=0 HSA_USERPTR_FOR_PAGED_MEM=0` + `cudaHostAlloc`): the load hung (presumably `O_DIRECT` cannot target a GTT mapping),
  the VRAM tier fell to 4 experts a layer and GTT is capped at 62.6 GiB.  Same registration path: mistral5's tier.
- [x] [perf][decode][dsv4][mtp] drafter `spec` sweep and confidence gate (2026-12-24): no change.  The gate already exists (each round takes the window
  with the most expected tokens/ms from calibrated per-draft chances, `docs/models/deepseek41.md`); `--spec` only caps it.  Served t/s, median of 8
  runs over two loads each in opposite order: code 38.0 / 37.5 / 34.3, prose 35.4 / 33.1 / 35.5 for spec 3 / 6 / 8 (spec 4, 4 runs: 35.5, 32.3);
  acceptance 0.81-0.83 / 0.76 / 0.74-0.78 on code, 0.54-0.60 on prose.  Load-to-load spread (~10%) is as large as any difference.  `spec` is not a
  `--config` key (the server refuses it): pass `--spec N` (the commented `"spec": 12` in the local mix128g config would not load).
- [x] [correctness][dsv4] `ds41_attn_mqa_parity` `drafter f16/f32 T4` fused-Q8_1 mismatch (2026-12-24): not denormals, the divide.  The quantizer is
  built with fast math, the fused writers are not; `q8_1_fm.cuh`'s HIP `fm_div` now emits the fast-math sequence.  Parity tests of the files that include it pass.

- [x] **HIP page-wipe wait stalled long prompts after prefill** (`core/vmm.cpp`): 10 ms of slack was added per released 2 MiB page, so a
  10 GiB tier lend (5188 pages) queued 57.3 s and the reclaim slept out what prefill had not used. The margin is now added once. Measured on the
  cold 17.5k prompt, time after the last chunk: 24.6 s -> 0.6 s (other runs, where prefill itself outlasted the wait, showed none). The six VRAM
  memory tests pass x5, but on kernel 7.3.9 they also pass with no wait at all, and a standalone repro found no corruption: the
  shorter wait is argued from the original measurements (still >= 2.5x each), not re-proven. Cold code-25k after the fix: 24.4 s to first token (52 s before); one reading on a busier box took 73 s, all of it in the chunks.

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

## Startup

- [x] qwen4 iq3 boot warning `fallback: dense_tc projection on native_mmvq (types 2 / 14, 32 / 8)`: suppressed on HIP in 45b8a0751 (dense_tc does not exist on AMD, so there is no fallback to report).  Checked by the commit, not yet by a boot.

## Attention splits, prompt rows, LDS banks (2026-12-25)

- [x] [dense][perf][qwen27] Decode attention: `decode_wmma_kernel` now takes one wave of blocks a tile
  (`decode_wmma_splits`: 2 x WGPs / KV heads = 21 on this card, was 64).  Two ~60 KB blocks fit a WGP and each stages its
  query rows, so a partial second wave runs alone.  16.7k cells 270 -> 203 us a call, 3k cells 69 -> 57 us.  qwen38-27b
  served: undrafted code-25k decode 26.25 -> 27.7 tok/s (+5.6%), drafted code-25k ~+4-5% at equal acceptance, short code /
  prose flat.  The 26k-cell case (was ~570 us a call) was not re-measured.
- [x] [correctness][dense][qwen27] `gqa_prompt_wmma.cuh`: a row's bits no longer depend on the chunk length (the group of 16
  cells a row sees partly is VALU fma; fp16 WMMA is an ulp off on zero x nonzero).  `gqa_attn_parity`'s "first N prompt rows
  differ in a longer call" checks pass.  Prompt speed 716.6 -> 710.0 tok/s (A/B/B/A, -0.9%).
- [note][perf] LDS bank conflicts looked for elsewhere (by strides and kernel times; the SQ LDS counters read 0 on this card):
  `gemm_amd_wmma_kernel` (stride 36 words) none; `mmq` x loads (strides 76 / 84 ints) none, its weight Y rows (40 ints) ~2x on
  the 128-bit loads only, not worth a change; inkling2 `attn_prompt_wmma_kernel` V staging puts a wave on 2 banks, and fixing
  it was -2.7% of that kernel = -0.3% of prefill (841 / 843 -> 821 / 818 ms): not taken.
- [x] [correctness][qwen4] `dec_commit_{parity,finisher,lazy}` failed in the full run: the 2026-12-24 determinism fix turned
  fp contraction off in `gdn_commit.cu` / `gdn_window.cu` only, while qwen4exp's state-only commit, per-layer recurrence, lazy
  and finisher kernels build the same step elsewhere.  The pragma now sits in the functions (`commit_pre_run`,
  `gdn_step_norm_body`, `gdn_step_commit_block`); all three pass, and served qwen4 IQ3 MTP replies equal `spec 0`'s bit for
  bit (4 prompts, 200 tokens, 72-80% accepted).
- [note][correctness] Full `ctest -j1` 2026-12-25 (default MODELS): 429 ran, 22 failed: those three (fixed above), 12
  museglimmer / pdl_order and `qsa_scores_parity` (known), 6 inkling2 GPU parity tests (the inkling2 entry in
  KNOWN_FAILING_TESTS.md).  A `./build.sh` into an empty build folder succeeds.

## Drafters and Glimmer (2026-12-25)

- [x] [feat][inkling2] DSpark drafter from the checkpoint's `mtp.safetensors` (BF16) instead of the Q8_0 GGUF: **not
  better**, the pack is unchanged.  A/B/B/A on copies of the pack, tok/s (drafts accepted), old | BF16: code 114.0 (.689)
  | 108.7 (.653); code-25k 82.9 (.678) | 78.3 (.648); prose 85.3 (.498) | 85.3 (.494).  Logs:
  `~/tmp/llama-ab/drafters-1225/`.
- [x] [feat][inkling2] incoai's DFlash2 drafter runs on HIP.  Its FP4 path (`fp4_dense`, block and head planes) is off
  on AMD: all blocks and the head screen use the Q8 window GEMM.  `dspark_graft.py --dflash2 DIR --config F --replace`
  puts it in a pack.  tok/s (accepted), DFlash2 against the current DSpark: code 116.4 (.733) / 114.0, prose 87.9 (.565)
  / 85.3, code-25k 84.6 (.692) / 82.9.  `inkling2_dflash2_parity` passes, the FP4 head test skipped on HIP.  Served
  greedy tokens and logprobs are identical drafted, with `spec 0`, and drafted again (four prompts; drafting 97-141
  tok/s against 72-77).
- [x] [feat][glimmer] a smaller Glimmer quant: the GGUF route takes IQ3_XXS / IQ3_S / IQ2 / Q5_K (and others with an
  mmvq and an MMQ kernel) in the projections; embeddings and head stay Q4_K.  unsloth UD-IQ3_XXS: 13.0 GiB on the card
  against 15.4 for Q4_K.  Teacher-forced against llama.cpp on the same GGUF: top-1 154 of 156, mean KLD 7e-4 / 1.5e-4
  (Q4_K: 155 of 156, 5e-4 / 6e-5); raw greedy code reply identical for 714 characters.  Served tok/s, medians of 6,
  Q4_K | IQ3_XXS: code 79 | 50, prose 57 | 38, code-25k 68 | 44; without drafting 32 | 35; 25k prompt 590 | 573.
  Q4_K is unchanged: same greedy tokens and logprobs as a4e264be1 with drafting on and off, same speed
  (A/B/.../B/A).  unsloth's GGUF declares 4-D shapes: the converter drops the trailing 1s.
- [x] [feat][glimmer] vision on the GGUF route.  `tools/convert/museglimmer_vision_graft.py` adds the INT4 mmproj GGUF's
  tower to a pack (MXFP8 attention and FFN down, BF16 FFN up); `--vision dynamic`.  Served on the 7900 XT: a test image
  (three shapes and a text) gets the same prompt token counts (908, 903) and the same answers as llama.cpp with that
  mmproj; 736 image tokens encode in 6.3 s the first time.  `museglimmer_vision_pack` (with
  `BASALT_MUSEGLIMMER_PACK` set to the grafted pack) and `museglimmer_vision_kernels` pass.
- [x] [perf][dsv4] DeepSeek's `code` speed (38 tok/s against 43-44 on 2026-12-22): **not a code regression**.  Same-day
  new / old (40177097a) / old / new, same pack and config, medians: code 38.1 | 37.5, prose 34.3 | 34.3, code-25k
  37.5 | 35.3, accepted .75 both.  The 12-22 build no longer reaches 43 either; what changed on the machine is not known.
  Logs: `~/tmp/llama-ab/ds41-rerun-1225/`.
- [x] [perf][inkling2] DFlash2 against DSpark with two requests (`max-running 2`, `bench.py -j 2 -n 3`, arms A B C C B A,
  total tok/s, DFlash2 | DSpark | off): code 136 | 131 | 115, prose 94 | 88 | 118, code-25k 96 | 92 | 88.  Replies are
  identical across the three.  DFlash2 is now in the S980 pack (`dspark_graft.py --replace`; `--roll-back` with
  `--undo-dir ~/models/undo-df2-inkling` restores the DSpark pack bit for bit).  Through `basalt-inkling2-mini` after the
  graft: greedy tokens and logprobs equal undrafted; code 114, prose 89, code-25k 89.

