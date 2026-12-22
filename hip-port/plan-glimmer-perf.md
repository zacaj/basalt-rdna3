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

### Still to do
- Prompt read: try llama.cpp MMQ (`prefill::mmq`, as `mistral5/prompt.cpp` `mmq_dense`) with wider windows instead of `native_q4k_mmq_kernel`.
