# Unattended TODO run, started 2026-12-28 ~23:00

Working through TODO.md top to bottom.  One entry per item: what was done, what was found, whether it was doable.
Measurements and scripts: `~/tmp/llama-ab/basalt-unattended-1228/`.

Status key: DONE (fixed/answered, moved to DONE.md), NOTED (investigated, left open with findings), SKIPPED (why),
PENDING.

## Before starting

- Committed the finished, uncommitted work of the previous session (`c97f0e469`, Glimmer prompt-window buffers).
- Disk: `/var/home` 5.8 G free, `/var/mnt/S980-A` 6.6 G free, `/var/mnt/3TB-D` 787 G free.  New packs go to 3TB-D.
- Python tests cannot run: `.venv` has no `pytest` (not installing packages without permission).

## Items (TODO.md order)

1. **Upstream paths off on HIP** (`launch_kq_rows`, 8-row Glimmer attention): NOTED.  Neither runs for any model here
   (shapes) or would be superseded (batched segments -> flash kernel).  Findings in TODO.md.
2. **HIP `hc_slice_tokens`**: DONE (answered: no size helps).  `hcslice.sh`, `hcslice.txt`.
9. **convert.py thin BASE crash**: DONE (refuses at the start, both --exl3 and --checkpoint).
3. **NemoChonk draft acceptance after the merge**: DONE (bug).  The merge's keys-only shortcut in `sdsa_keys`
   offset the QKV weight as MXFP8; thin packs are K-quants, so the MTP cache rows of accepted tokens were garbage.
   Not the sampled-drafting bias fix `10f5bbd33` (checked with a build without it).  Fixed, matches the full product
   token for token.  `m5bench.sh`, `m5cli*.sh`.  Upstream has the same code (affects any non-MXFP8 pack): worth
   reporting upstream.
4. **No-contract source list**: DONE (checked, complete).  `ctest4.log`, `kq.log`.
30. **LDS remap in Glimmer flash attention**: DONE (-6% of prompt windows, same output).  The NemoChonk and Inkling-2
    ones are still in TODO.md.
38. **Glimmer Q4_K pictures**: DONE (bug: pictures were ignored).  `vis.sh`, `vis-{old,new}.out`.
39. **dequant_bf16_test**: DONE (already fixed before this run).
5. **Upstream paths with no HIP body**: NOTED.  Only the qsa stream scorer (Qwen4 prompts past ~65k tokens) might be
   worth porting; findings in TODO.md.
23. **Glimmer batched != solo**: PARTLY DONE.  Segments now take the flash kernel (2 undrafted slots identical,
    batched speed +7 to +18%).  The rest is the Q4_K window WMMA (exact with it off, at half speed: your call) and
    something else when drafting.  `bid.sh`, `bid2.sh`, `bid-*.json`.
6/7. **PCIe expert reads on HIP**: DONE, not worth it: `dm_tail=0` is ~18% slower than the default on Flash-Next, and
    `pcie_admit` wins back 0-4%.  `pcie.sh`, `pcie-*.log`.
8. **STQ per-expert packs' low hit rate**: DONE, a real bug (upstream's too, CUDA paths the same): size-blind swap
    pairing.  `stq2` with 5,900 VRAM experts 75% -> 96% on `code`; table in DONE.  `stqhit.py`.
18. **Trellis codebook in LDS (grouped down)**: TRIED, not worth it (8-11% slower kernel), reverted.  `lds.sh`.
13. **Host KV copy engine**: ANSWERED: compute blit for VMM host memory, SDMA only for registered / pinned.  Fix not
    attempted (needs a different allocation or HSA copies; ~10 ms of 34 a window at best).  `copyprobe/`.
--. **qwen4-only paths to share**: DONE as a read-through (table in DONE); the one not already on the list is moving
    inkling2 onto `prefill::DenseGemm`.
!!  **Drafted NemoChonk at 2+ slots crashed** (GPU page fault), since the upstream merge.  FIXED and committed
    (`history_flush` embedded Q4_K rows as BF16).  Upstream has no Q4_K embedding path there; `session_tp2_draft.cpp`
    would need the same if TP2 ever ran a thin pack.  `crash/`.
10. **NemoChonk slots**: DONE (table in DONE).
11. **code-25k slot sweep + profiles**: DONE (tables in DONE).  qwen27 ran at 48k (50k is 12 MiB short of KV).  New
    item from it: Glimmer's ~5.8 ms GPU idle gaps (cause not found; possibly a 2x).
15. **mistral5 multi-slot**: not started beyond the profile (4 slots: GPU 83% busy, no single hot spot).
26. **Drafting off above X slots**: looked into; thresholds in TODO; building it is your call.
20. **Qwen4 8-slot profile**: profiled; Carnelian's wide-batch kernels not ported (a kernel port of its own).
12. **mistral5 host KV identity**: DONE, identical at equal expert placement (to 300 tokens; longer prompts don't
    repeat in either mode).  `kvh/`.
14. **--kv-resident N**: PLANNED, not built (`plan-kv-resident-n.md`): memory-planning changes in two engines and one
    open choice (Glimmer `auto`).
--. **Glimmer GSQ-RCO pack** and **k_hip_wmma_q256 port**: DONE (tables in DONE).  Pack on 3TB-D, `llm basalt
    glimmer-gsq`.  New kernel `native_mmvq_hip_q256.cu` (from Strata, MIT notice kept), used by Glimmer only.  The first
    version was ~half of Q4_K's speed; with the port it is about level on `code-25k` and `prose`, ~75% on `code`.
    Upstream-relevant: nothing (the kernel is HIP only).  Scripts and logs: `gsq/`, `port/` (`extract.py` regenerates
    the decode header from Strata).
--. **Glimmer pack test failures**: DONE.  `draft` and `skip_resume` were test expectations (NVFP4 reference values,
    4096-row chunks) and now pass on Q4_K; `batch_draft` cannot fit eight drafted slots on 20 GB.  `acc/` holds the
    llama.cpp against basalt draft acceptance run.


## qwen27 PROMPT16 threshold (2026-12-29) - done
- Crossover is now between 256 and 384 rows (was ~2500 with 8 MiB slices).  Default set to 384.  Data: `$S/p16/`,
  odd-length identity check `$S/odd/` (`$S` = ~/tmp/llama-ab/basalt-unattended-1228).

## Glimmer uncensored EXL3 (2026-12-29) - done
- Decoder written for this (`$S/exl3/exl3glm.py`, not in the repo), tensor mapping checked against meta's Q4_K
  (correlation 0.98-0.99).  GGUF -> pack -> `museglimmer_vision_graft.py` (the EXL3 config folder is refused by the
  graft: use the release config folder `Muse-Glimmer-1.5-30B-config`).
- `llama-quantize Q4_K` = Q4_K_M; `--pure` needed (see DONE).
- With vision: max-running 2 and 4 refuse to load even at 100k context (3335 MiB needed, 3084 available).  The config
  has 1 slot at 250k; without "vision" 4 slots should fit as the usual Glimmer pack does (not tried).
- The EXL3 download (17 GB, `/var/mnt/3TB-D/models/Muse-Glimmer-1.5-30B-Uncensored-exl3-SC-4.0bpw/`) can be deleted.

## Expert reporting, dsv4 / FN "degraded" (2026-12-29) - done, details in DONE.md
- Verdict: not an engine regression (the pre-merge build is as slow today).  Data and scripts: `$S/regr/`.  The old
  build is in `/var/mnt/3TB-D/tmp/basalt-7b1/` (a `git archive` export, not a worktree; safe to delete).

## Glimmer decode gaps, second pass (2026-12-29) - not solved
- Findings are in the TODO item.  Scripts: `$S/busy/`.  Lesson: `gpu_busy_percent` counts a waiting queue as busy.

## Where the run stopped (2026-12-29, ~12:20)
Left in TODO.md, and why:
- **Yours to decide**: drafting off above X slots; Glimmer batched identity (`BASALT_Q4K_WMMA`); the window WMMA
  kernel elsewhere (+10% on qwen27 `code`, loses bit-exact drafting); `--kv-resident N` (question in its plan); KV
  format / pool trade-offs; the NEEDS USER items; a DeepSeek re-run after a reboot; one Glimmer run with
  `squint-igpu-mirrors` stopped.
- **Large ports, not started**: qwen4 wide-batch kernels, tree drafting, GPU-planned MoE tail, kernel fusions, mistral5
  copy-ahead (measure the link's idle time first).
- **Small, under a few percent**: LDS remaps, `vsub4_nosat` in MMQ tile loads, dsv4 vector loads.
- **Rounding order, not localized**: mistral5 chunk-length identity, Glimmer Q4_K window width.  Seen today: NemoChonk
  is not bit-exact drafted against `spec 0` or cold against cached either.
- Build note: `/var/home` has ~4 GB free; one build died with a linker bus error (two Chrome processes got SIGBUS
  within seconds, so likely the disk filled for a moment).

## Glimmer decode gaps, solved (2026-12-29): a profiler artifact
- Kernel timestamps bunch inside the packet batches rocprofv3 causes; trace idle time only with
  `DEBUG_HIP_GRAPH_BATCH_SIZE=1`.  Details in DONE.md.  Supersedes the "possibly 2x" above.

## Glimmer window matmul share by quant (2026-12-29)
- Served `code`, temp 0, spec 12, 1 slot, traced with batch 1: Q4_K 50 ms/round (matmul 77% of kernel time), GSQ-RCO
  IQ3_S 64.5 (74%, `q256` wmma), unsloth IQ3_XXS 57.8 (79%: `q256` 51% + the Q4 kernel 29%).  STQ packs do not load on
  HIP (kernels not ported).  `~/tmp/llama-ab/basalt-unattended-1228/quant/`.

## Glimmer: would another Q4 compute faster? (2026-12-29)
- Meta's INT4-Q4_K is a real asymmetric fit: per 32 weights `dmin*min / (d*scale)` is 6.4 to 8.6 (p10-p90, median 7.5),
  so the min term cannot be dropped losslessly.  No window kernel here takes Q4_0.
- The Q4_K tensors are 15.67 GB, ~20 ms to read once at 800 GB/s; `native_q4k_wmma` takes 33.5 ms a round.  Not tried:
  stubbing its float epilogue to see what that costs.

## Glimmer Q4_K window kernel: what the scales and minimums cost (2026-12-29)
- `mmvq_wide_parity --bench` on Glimmer's shapes, T=13, 15 runs, weighted over 52 layers, L2-cold: as is 35.3 ms a round
  (the trace has 33.5), no min term (one scale per 32, as Q4_0) 29.1, no scales at all 28.2; ~20 ms reads the weights
  once.  So the min term is ~6 ms (18%) of the kernel, ~12% of a 50 ms round, and the scale alone ~1 ms.  Temporary
  variants not kept; `~/tmp/llama-ab/basalt-unattended-1228/epi/`.  Not tried: precompute `d8` and `d8*isum` as floats in
  LDS to cheapen the min term with the pack unchanged.
