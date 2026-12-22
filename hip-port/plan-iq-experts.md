# Plan: faster IQ1 / IQ2 expert kernels (DeepSeek V4.1 Flash on the 7900 XT + 265K)

Status: draft, nothing changed yet. Profile numbers are in TODO.md, "DeepSeek V4.1 Flash".

## What is in play
- Experts: 37 of 40 layers are pure IQ1_S / IQ1_M; 3 layers have an IQ2_XXS down matrix. IQ1 comes first, IQ2 barely matters for this pack.
- CPU decode: `src/kernels/cpu/iq1_avx2_rows.inc` (AVX-VNNI build on the 265K), bit-exact against ggml. 13 workers, ~61 GB/s.
- GPU decode: `src/kernels/cuda/gu2.cuh` (`native_gu2<19,19>`, ~19% of GPU decode kernel time without the CPU wait), `native_down_sub8_kernel<19>` (~6%).
- GPU prefill: `src/prefill/mmq/instances/mmq_iq1_s.cu` (part of `mul_mat_q`).

## Phase 0: measure (no kernel changes)
1. CPU: rows/s of the IQ1 kernel on real expert rows at 1 / 4 / 8 / 13 threads, P-cores and E-cores separately.
   Scales with threads and stays well under 79 GB/s -> compute-bound, kernel work pays. Flat near the limit -> stop CPU work.
2. GPU: per-launch time and achieved GB/s for gu2, down_sub8 and the IQ1 MMQ, alone on a quiet card.
3. Bench: `tests/kernels/native_expert_bench.cpp` (real GGUF rows, bit check) if it covers IQ1 and takes this pack's experts;
   otherwise a small harness. Not checked yet.

Output: ms per token that each kernel could save. Decide the order from that.

## Phase 1: CPU (only if compute-bound)
Candidates: better grid-index / table load sequence, unroll across rows per token, P/E-aware chunk sizes. Needs a per-function view first.

## Phase 2: GPU decode
Candidates: staged codebook for the down kernel (as in the Qwen IQ3 note), gate/up rows per warp. The Qwen gate/up experiments were all negative, so
expect little there.

## Phase 3: GPU prefill
IQ1 MMQ tile shape and load-ahead. Only after the run-to-run ffn swing (7-50 s for the same chunk) is explained: it hides gains under ~30%.

## Rules
- Output bits unchanged per kernel: parity tests (`iq1_avx2_test`, `iq1s_parity`, `prefill_mmq_iq1s_test`) pass before and after.
- A change stays only if it helps end to end (`bench.py`, served, interleaved A/B, several runs).

## Expected
Rough: 5-10% decode in total. CPU share unknown until Phase 0.

## Phase 0 results (2026-12-22)

CPU, IQ1 kernel over a 4 GiB arena (synthetic weights), pinned threads, P-cores first. "read" = plain AVX2 read, same threads.
The NAS sweep was running on the box (load 2-5); `iq1_avx2_test` parity: 0 failures.

| tokens/expert (IQ1_S) | 1 thr | 4 | 8 | 13 | 19 | read at 13 |
|---|---|---|---|---|---|---|
| 1 | 7.1 | 28.9 | 55.1 | 67.5 | 65.4 | 70.6 GB/s |
| 2 | 5.6 | 22.5 | 43.9 | 57.3 | 63.2 | 68.7 |
| 3 | 4.9 | 19.3 | 38.0 | 49.6 | 57.3 | 68.9 |

IQ1_M (1 token) at 13 threads: 63.1. One E-core does 5.2 vs 7.1 for a P-core.
-> At 13 workers one token is bandwidth-bound (95% of read); 2-3 tokens have 20-40% left. The engine averaged 61-63 GB/s.
   Guess: 10-20% on pool throughput at most, i.e. 3-5% of decode. The token-count mix in a real run was not measured.

GPU, from the decode launches of the 2026-12-21 kernel trace (time against groups per launch; 1 group = 1 expert, DeepSeek n_ff 2304):

| kernel | bytes per group | 5 groups | marginal |
|---|---|---|---|
| `native_gu2_kernel<19,19,160>` | 4.6 MB | 119 us, ~190 GB/s | 18 us/group, ~250 GB/s |
| `native_down_sub8_kernel<19>` | 2.3 MB | 43 us, ~270 GB/s | 6 us/group, ~370 GB/s |

-> gu2 is compute-bound at about a third of the card's 800 GB/s (Qwen's IQ3 gate/up reached 390-490). It is ~0.7 s of the 7.3 s code
   window: reaching 400 GB/s would save ~3-4%. down has less to give (~0.3 s in total).
   Caveats: several tokens can share an expert (not in the trace), and launches overlap the CPU wait queue.

Overall: CPU 3-5% and GPU 3-5% of decode, at most. Not measured: the IQ1 prefill MMQ.

## Phase 2 result: gate/up (2026-12-22)

`native_gu2_kernel<19,19,160>` used 256 VGPRs and spilled (132 B): its five 32-call passes were fully unrolled. AMD + 5120 rows now keep the
pass loop rolled (`gu2.cuh`): 104 VGPRs, no scratch. `iq1s_parity --bench` (6 experts, gate/up + SwiGLU + down), us per call, output hashes identical:

| IQ1_S/IQ1_S tokens per expert | 1 | 2 | 3 |
|---|---|---|---|
| before | 141 | 171 | 188 |
| after | 99 | 115 | 156 |

Unroll 2 was slightly worse than 1. IQ1_M takes another kernel (unchanged; its registers not checked). KC=80 (2560 rows, Qwen) keeps the old unroll: untried there.
In the engine (rocprof, us per gu2 launch by groups; old from a served run, new from a CLI run): 1 group 30 -> 21, 5 107 -> 63, 10 201 -> 102.
down_sub8 (unchanged code) stayed level. End-to-end A/B (interleaved, 15 runs each) INCONCLUSIVE: load climbed 2.5 -> 20 during it; code
44.6 -> 43.2 tok/s median, prose 37.4 -> 38.4. Redo on a quiet box: `bin/basalt.before-gu2` against `bin/basalt`.
Both old and new binaries can SIGSEGV "in idle" at exit (seen under rocprof; the known shutdown crash in TODO.md).

Rerun with fixed settings (pool-workers 7, ram-reserve-mib 14500 -> 69.1-70.4 GiB in RAM, VRAM tier 10.76 GiB; load steady ~12; 4 alternating
rounds, 20 runs each), median tok/s before -> after: code 42.1 -> 44.2 (+5%), prose 36.3 -> 37.3 (+3%). Per-round medians: after ahead 7 of 8, 1 tie.
NOTE: `resident-budget-gib` is not a plain RAM cap: it drops the VRAM tier's hot copies (4 of 384 a layer).
