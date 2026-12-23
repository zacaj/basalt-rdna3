# Glimmer (Q4_K, 7900 XT) profile + optimize

Target: both prompt read and decode. Method as for Qwen 4 / NemoChonk: served baseline, `rocprofv3 --kernel-trace`,
change one kernel at a time, verify, A/B, commit each win separately (only when asked).

Earlier state and design notes: `glimmer-q4k-plan.md`.

## Steps
1. Baseline: `bench.py` code / prose / code-25k at `--spec 12` and `--spec 0`, label `glimmer-perf base*`.
2. Profile: kernel trace of the prefill, the plain decode step and the drafted window.
3. Rank kernels by share x plausible gain; pick the first.
4. Per change: unit/bench test of the kernel where one exists, greedy identity against the old binary,
   KLD vs llama.cpp (`glimmer_q4k_logits.py`) if numerics can move, then served A/B.
5. Record results below and in `TODO.md`.

## Results

### Baseline (2026-12-22, 7900 XT, `bench.py`, label `glimmer-perf base*`)
| | code | prose | code-25k |
|---|---|---|---|
| spec 0 decode tok/s | 29.4 | 29.9 | 24.1 |
| spec 12 decode tok/s | 64.8 | 42.1 | 39.8 |

Prompt read on code-25k: ~521 tok/s. Pack now at `/var/mnt/S980-A/export/models/` (`configs/basalt-glimmer-q4k.json` still names `~/models/`).

### Kernel profile (share of summed kernel time)
- Plain decode, short context: `native_q4_k_mmvq_kernel` 79% (~630 GB/s, bandwidth-bound), `attn_mma_kernel` 11%; ~4-5 ms/token of launch gaps.
- Plain decode, 25K context: `attn_mma_kernel<1,2,16>` 32% (233 us a layer).
- Prompt read, 25K: `native_q4k_mmq_kernel` ~89% of prefill, `attn_flash_kernel` most of the rest (128-row windows).
- Drafted decode (spec 12): `native_q4k_wmma_kernel` 81%.

### 1. Flash kernel for decode rows (done 2026-12-22, default; `BASALT_NO_FLASH=1` turns it off)
- `attn_flash_kernel` gained the queries' second fp16 term for decode rows (`LO`); F16 / I8 caches without a tree use it
  with 128-key chunks. Attention 233 -> 32 us a layer at 25K (measured before `LO` was added).
- `bench.py`, baseline -> new (code / prose / code-25k): spec 0: 29.4 -> 34.2, 29.9 -> 34.1, 24.1 -> 32.7;
  spec 12: 64.8 -> 65.3, 42.1 -> 46.3, 39.8 -> 52.7. Prompt read unchanged (~523 on code-25k).
- llama.cpp logits (93 / 63 / 2900 positions), old -> new: int8 top-1 92/62/2872 -> 93/62/2875, long-text mean KLD
  9.9e-4 -> 1.18e-3; fp16 92/62/2875 -> 93/63/2876, 7.5e-4 -> 6.7e-4.
- Greedy text differs from the old kernel after a few hundred characters (the old binary repeats itself exactly):
  different key chunks, so different summation order (inferred, not isolated).
- Not checked: ctest, `--max-running` > 1, `--kv fp8` / `nvfp4` (they stay on `attn_mma_kernel`).

### 2. Prompt read on the MMQ GEMM (done 2026-12-22, default; `BASALT_GLIMMER_MMQ=0` turns it off)
- Prompt windows (> 16 rows) run their products on `prefill::mmq` (`session_q4k.cpp`). code-25k: 523 -> 635 tok/s.
- `mmq.cuh`: the J = 96 preference no longer splits a launch of 97..J_best columns into two column tiles (Glimmer's 128
  rows: 551 -> 632 tok/s). Both picks are fixup-free there, so bit-identical by the file's own rule; shared code, not
  re-measured on other models.
- Fixed on the way: `Shared::act` held 64 rows, and a Q4_K window's attention writes 128.
- llama.cpp logits after a 1403-token prompt read, 1500 positions, int8: top-1 1488 (MMQ) / 1491 (old), mean KLD
  1.18e-3 / 1.11e-3. `score=1` never reads a prompt window: score a tail (`score=N`) to test this path.

### Still to do (prompt read)
- Profile at 635: MMQ ~80% of kernel time (~1.19 ms/token), prompt attention ~12%.
- llama.cpp `llama-bench`, same GGUF, same 25474 tokens: 713 at `-ub 128`, 876 at `-ub 512` (basalt 635). The earlier
  757 / 941 figures were 4K prompts; do not compare them with a 25K read.
- MMQ kernel update, looked at and not done: per token at 128 rows, upstream's MMQ 1.155 ms vs basalt's 1.259 (9%, ~7% of
  the read). Upstream RDNA3 `Q4_K` configs differ: no stream-k, mostly I = 64 rows with 128 threads (basalt: I = 128,
  256 threads, stream-k; its direct WMMA path asserts that shape, `mmq_vec_dot.cuh`).
- Tried: stream-k off alone in `mmq_config.cuh`: 635 -> 556. Reverted.
- Wider windows: 256 rows gave 632 -> 666 (+5%) but no longer fit `max-context` 180000 (~300 MiB short). Not kept.
  It also needs the graph key's 8-bit `rows` widened (`session_forward.cpp`).
