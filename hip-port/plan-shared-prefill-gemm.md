# Plan: one dense prompt product for Flash-Next, qwen35, mistral5 and Glimmer

Status: steps 1-3 built and checked, step 4 measured (passes), 2026-12-26; step 5 done as a wider window, 2026-12-28.

## Why

Each engine decides for itself how to run a dense prompt product on a weight format: `prefill::Gemm` (qwen4exp),
`chunk16` / `gemm` (dense engine), `dense16` / `mmq_dense` (mistral5), `q4_product` and MMQ in `session_q4k.cpp`
(Glimmer).  The kernels under them are shared; the choice is not.  A new format or a speed fix lands in one engine at a
time.  `gemm16_blocks` is already a second copy of `Gemm::native`'s slicing loop.

## Target

`prefill::Gemm` (already in namespace `basalt::prefill`) moves to `include/basalt/prefill/gemm.hpp` and `src/prefill/`,
and is what all four call.

- In: input rows (FP16, or FP32 which it converts), a weight (ggml type, rows, cols, blocks or BF16 / int8 copy), a row
  stride and the output.
- It chooses the kernel: hipBLASLt / cuBLAS, the gfx11 16-bit GEMM, int8 (Q8_0 and `i8`), or MMQ below the caller's row
  cutoff.
- It says how much scratch and activation buffer a chunk of T rows needs, so each engine's memory plan asks it.
- Per-caller settings, so that no model's output changes by moving:

| Caller | Row cutoff for converting (below it: MMQ) | Q8_0 |
|---|---|---|
| Flash-Next / Qwen4 | none, as now | int8 cores, as now |
| qwen35 | 2500 (`BASALT_DENSE_PROMPT16_ROWS`) | as now (MMQ or converted) |
| mistral5 | 0, as now | MMQ, as now |
| Glimmer (new path) | measured in step 4 | measured in step 4 |

Stays with qwen4exp: the PLE warm-up (`warm_ple_products`), hc8 dequantize (`bf16_w`'s 8-bit copy), `swiglu_pair_f16`
unless another caller wants it.  `gemm16.cu` keeps the kernel; `gemm16_blocks` goes.

Out of scope: the layer walks (attention, norms, caches), decode window kernels, routed experts, FP8 / FP4 plane
products (they stay where they are until a caller needs them through this class), and the other engines (inkling2,
deepseek41, hy4flash, ernie55, gemma4, glm5next).

## Steps

Each step ends with output bit-identical to before it (next-token logprobs over prompts on both sides of every cutoff,
greedy text) and is its own commit.

Step 1 as built: the common class is `prefill::DenseGemm`; qwen4exp's `prefill::Gemm` derives from it (PLE and
prompt-kernel warm-ups, 8-bit copies, `swiglu_pair_f16`), so no caller changed.  Steps 2-5 use `DenseGemm`.  Checked:
Flash-Next and Qwen4-35B logprobs identical on 15 prompts of 40-5000 rows, `code-25k` read 2341/2334 -> 2333/2343
tok/s, same expert slots and free VRAM, ctest only `museglimmer_stq_dense_parity` (known).

Step 2 as built: `bind_blocks` / `converts` / `block_input` / `block_product` on `DenseGemm`, from the caller's buffers
with no BLAS handle.  The converted path calls `gemm16_blocks`, not `native()`, whose thin kernel (at most 256 rows)
sums in another order; step 3 has to settle that before dropping `gemm16_blocks`.  Checked on the 27B: identical on the
same 15 prompts at the default cutoff and with every chunk converted, `code-25k` read 848/833 -> 841/837 tok/s, same
free VRAM, ctest as in step 1.

Step 3 as built: mistral5 binds its own `BlockBuffers::admits` (Q3_K-Q6_K, K a multiple of 64, the model's widths, from
the first row).  `dense16` and `mmq_dense`'s two branches are gone; `gemm16_blocks` stays (see step 2; `gemm16_parity`
uses it too).  Checked on NemoChonk: identical on the 15 prompts as run and with `BASALT_M5_DENSE_MMQ=1`, `code-25k`
read 2119/2109 -> 2098/2115 tok/s, same free VRAM, ctest as in step 1.

1. **Move.**  The class to common code, qwen4exp the only user.  No behaviour change.
2. **MMQ choice and FP32 input.**  Add both; move the dense engine onto it and drop `chunk16`.
3. **mistral5** onto it; drop `dense16`, `mmq_dense`'s own branch and `gemm16_blocks`.
4. **Glimmer gate**, before porting anything.  At 4096 rows: the time of the Q4_K attention (flash kernel over a chunk)
   and of the products, and the VRAM of the chunk buffers at `max-context 50000`.  Stop if the expected `code-25k`
   gain is under 5% or they do not fit at that context.
5. **Glimmer chunked read** for GGUF quants: large chunks in `PromptPath` with these products, the attention from step
   4, the drafter's taps.  No product code of its own for any quant.

Steps 1-3 are worth doing whatever step 4 says.

## Step 4 result (2026-12-26)

Passes.  The plan's 4096 rows is wrong for Glimmer: its KV ring holds `kChunk` = 2048 rows past a checkpoint.

- Trace (CLI, 16.5k tokens, 128-row windows): MMQ and its split-K fixup 21.0 of 24.9 s, attention 2.6 s.
- Products alone, back to back, ms per layer per 2048 rows: MMQ at 128 / 256 / 1024 / 2048 rows 59.0 / 57.6 / 47.0 /
  44.6; converting at 2048 47.4, and 39.2 taking the faster of the two per matrix (FFN down, K 19968, stays on MMQ).
  The real 128-row windows run at 49.6, so the benchmark is good for ratios only.
- Estimate for `code-25k` (611 tok/s served now): 2048-row chunks on MMQ about +25%, with conversion where faster
  about +35-40%.  The attention's time is taken as unchanged (not measured at 2048).
- VRAM at `max-context 50000` with the drafter: 2900 MiB free with everything loaded; chunk buffers about 0.7 GB
  (from the shapes, not built).

So step 5 is worth doing on MMQ alone; conversion is a second, smaller gain on top.

## Step 5 experiment (2026-12-27): widen the Q4_K window instead of porting `PromptPath`

`body_q4k` already reads any number of rows (MMQ, attention in groups, drafter taps).  Temporary builds with `kQ4Rows`
raised and the q8_1 buffer's size capped at 320 rows (CLI, 16541 tokens, max-context 50000):

| `kQ4Rows` | 128 | 512 | 1024 | 2048 |
|---|---|---|---|---|
| read, s | 25.7 | 23.7 | 21.8 | 21.8 |

Same first tokens.  At 2048 the MMQ kernels take 17.5 s against 21.0 (attention unchanged at 2.6 s), less than step 4
estimated.  Converting the faster matrices is estimated at another ~2 s on top (not built).

- VRAM at 1024 rows: about 400 MiB more (50k: 2900 -> 2492 MiB free).  **At max-context 180000, the user's config, the
  load is refused** (needs 3204 MiB of 3118 available).  Every `Shared` buffer grew with the constant, so a prompt-only
  set would be smaller; by how much is not measured.
- The served engine aborts on another q8_1 quantize of 1024 rows (the CLI did not reach it); not localized.

## Step 5 as built (2026-12-28): `kQ4Rows` 1024, no `PromptPath` port

The abort was `MAX_QUANT_NCOLS` (320 rows a q8_1 quantize): the planner sizing the q8_1 rows for the window, then the
drafter's taps and context commit.  Now `kQ8Rows` (256) sizes that buffer and the drafter works in slices of it; without
the prompt GEMM (`mmq_`) a window stays at 256 rows.

Served, drafted, against 128 rows (`~/tmp/llama-ab/hostkv/`, `w-auto` against `gl-res`): `code-25k` read 583 -> 694
tok/s, 141k 427 -> 485, decode the same per drafting round.  VRAM at load +404 MiB (2530 MiB free at 180k with the
default reserve, about 1.1 GiB once the KV is backed); `--kv-resident auto` still keeps all layers on the card there.
Resident at 170k with a 1536 MiB reserve no longer loads.

**Accepted as not bit-identical** (user, 2026-12-28): prompts up to 128 rows match the 128-row build; longer ones keep
the first greedy token, its logprob off by up to 0.04.  Whether the GEMM or the attention sums differently is not
isolated.

## Checks

- `ctest` for the prefill, gemm, dense, mistral5 and qwen4exp kernels, against `KNOWN_FAILING_TESTS.md`.
- `bench.py code-25k` old / new / new / old per moved engine; short reads (32-4096 rows) with the harness in
  `~/tmp/llama-ab/basalt-q27g16/`.  No step may be more than 2% slower.
- Start log: free VRAM and expert slots as before (`Gemm` may bring a BLAS handle into engines that have none).
- Lints in `tools/`.

## Risks

- **CUDA.**  `Gemm` is also Flash-Next's NVIDIA prompt path, with one cublasLt algorithm pinned per shape so a row's
  bits do not depend on its chunk.  It cannot be built or tested on this machine.
- **Bits.**  Moving an engine changes output if it lands on another kernel or slicing.  Every step compares.
- **Another session** is editing this tree; step 1 touches many qwen4exp files.

## Decided (user, 2026-12-26)

- CUDA is checked when the NAS pulls, not before step 1 is committed (TODO.md, [nas]).
- Glimmer is tested at a 50k context, so step 4's VRAM question is asked at `max-context 50000`.
