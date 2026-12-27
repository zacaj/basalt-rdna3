# Plan: NemoChonk dense prompt products on the 16-bit GEMM (HIP)

Written 2026-12-26. Nothing built or changed yet.  Scan work is separate: [plan-nemo-scan.md](plan-nemo-scan.md).

## Why

CLI trace, 16.7k tokens, 2026-12-26 (`~/tmp/llama-ab/basalt-nemo-pp-1226/trace`): prompt 8.77 s profiled.

- Dense `mul_mat_q` (Q3_K / Q4_K / Q5_K) is 2.36 s.  It runs at 40-49 TOPS, also standalone (`mmq.txt`).
- Flash-Next dequantizes its K/IQ trunk to FP16 per chunk and runs `gemm16_amd_kernel` at about 80 TOPS
  (`Gemm::native`, `qwen4exp/prefill/gemm.cu`).  Its dequant cost 16 ms of 10 s.
- Estimate: 2.36 s -> about 1.4 s + dequant, so about +11% prefill (1900 -> 2150 tok/s profiled).

## Scope

In: HIP, thin (GGUF) packs, the prompt path's dense products (`PromptPath::mmq_dense`: fused input projections,
attention, dense MLP layers, latent / shared-expert matrices).
Out: routed experts, decode, CUDA, tensor split (`prompt_tp2`), other models' behaviour.

## Phase 0 - check the estimate alone (gate)

Scratch benchmark beside `mmqbench`: `dequant_f16` + `gemm16` at 3072 x 18432 x 16384 and at the smaller dense
shapes, for Q3_K, Q4_K, Q5_K.

- Gate: dequant + product is at least 1.4x faster than `mmq` on the large shape.  Otherwise stop.
- Find the smallest product where it still wins (dequant is paid once per chunk, so short chunks win less).
- Compare FP16 and BF16 operands (speed, and error against an FP32 reference).  `mistral5` already makes BF16 rows
  (`bk::f32_to_bf16_bulk`), and BF16 cannot overflow on large activations.

### Phase 0 result (2026-12-26): passed

`~/tmp/llama-ab/basalt-nemo-pp-1226/g16/` (`g16bench.cpp`, `results.txt`): `Gemm::native` (dequant + product) against
`mmq` (quantize + product), random weights, 7900 XT.

| W x K x T (W = outputs) | scratch | Q3_K | Q4_K | Q5_K |
|---|---|---|---|---|
| 18432 x 3072 x 16384 | 108 MiB | 1.42x | 1.25x | 1.29x |
| 18432 x 3072 x 16384 | 8 MiB | 1.70x | 1.50x | 1.54x |
| 18432 x 3072 x 2048 | 8 MiB | 1.41x | 1.28x | - |
| 4096 x 3072 x 16384 | 24 MiB | 1.86x | 1.71x | 1.74x |

- Use **8 MiB row slices**: faster than the whole matrix, and it drops the VRAM question.  2 MiB is slower again (1.20x).
- Other dense shapes: 1.3-2.3x.  At a 287-row tail it breaks even (0.98-1.3x), so no size threshold is needed there.
- Error against an FP32 reference (512 x 3072 x 64): 2.9e-4 relative RMS, `mmq` 5.4e-3.
- Estimate still about +11% prompt read.
- Not measured: BF16 operands (`native` takes FP16 only, so BF16 needs a BF16 dequant).  Phase 2 uses FP16 as
  Flash-Next does, and must check NemoChonk's prompt activations stay inside FP16 range (65504).

## Phase 1 - share the kernel

- Move `gemm16_amd_kernel`, `gemm16_fits` and its constants from `qwen4exp/prefill/gemm.cu` to `src/prefill/`
  (own `.cu`, as CONTRIBUTING "Logic exists once").
- Add one shared call for "K-quant blocks x 16-bit rows": dequantize into a scratch in row slices, multiply.
  `qwen4exp` `Gemm::native` uses it too if that does not change its bits; otherwise leave it.
- Check: Flash-Next and Qwen4 give identical greedy replies and logprobs, `code-25k` within noise.

### Phase 1 done (2026-12-26, uncommitted)

`src/prefill/gemm16.cu` (`gemm16`, `gemm16_fits`, `gemm16_blocks`), `tests/kernels/gemm16_parity.cpp`.  `qwen4exp`
calls the shared kernel; its `Gemm::native` is left as it was (it also takes the thin kernel, so moving it would
change bits).

- `gemm16_parity`: Q3_K-Q6_K, rel. RMS 8e-7 to 2.5e-6 against FP64; two chunks and row slices give the same bits.
- `greedy_identity.py` old against new, `--short-read 0`: identical on Qwen4-35B IQ3_XXS and Flash-Next IQ3_XXS.
- `code-25k` prompt read old/new/new/old: Qwen4 4031 / 4046 / 4032 / 4056, Flash-Next 2339 / 2344 / 2337 / 2335.
- `ctest -R 'prefill|gemm'`: 36 passed, 3 of them skipped.

## Phase 2 - use it in mistral5

- `mmq_dense`: take the new path for supported types above the Phase 0 size; else `mmq` as now.
  It covers all three callers (`mx8`, `mlp_thin`, latent down).  Outputs stay FP32.
- Memory: a dequant scratch in the prompt layout and in the start's memory plan.  A full 3072 x 18432 matrix is
  113 MB; row slices allow less.  Start at 32 MB and measure.
- Switch: `BASALT_M5_DENSE_MMQ=1` goes back to the old path (README diagnostics table).

### Phase 2 done (2026-12-26, uncommitted): on by default

`BASALT_M5_DENSE_MMQ=1` goes back to MMQ (old = switch set, new = default).

- Speed (served, `bench.py -n 3`, old/new/new/old): code-25k prompt read 1915.1 / 2097.6 / 2097.6 / 1920.7 tok/s
  (+9.4%, gate was 5%).  Decode 108-126 tok/s on both, ordering follows draft acceptance (0.6-0.7).  CLI, 16.7k
  tokens, one run each: 8765 -> 7986-8071 ms.
- VRAM: unchanged in the served start log (213 of 512 experts a layer on the card, 1486 MiB free, both).
- FP16 range: largest activation into these products about 252.
- `ctest -R 'mistral5|gemm16'`: 11 passed, 2 skipped (peer_exchange, tp2: two cards).
- Against llama.cpp (15 prompts of 1000-2000 tokens, next token only, llama with `--n-cpu-moe 999`): top-1 15/15
  for old and new; mean |dlogprob| over tokens above 1% 0.073 old, 0.076 new (median 0.049 / 0.042).  No accuracy
  change is visible either way: llama quantizes activations to 8 bits itself and the gap between old and new is as
  large as each one's gap to llama.
- Greedy text differs between old and new (expected: the rounding changed).
- Not identical across prompt chunk lengths (`prefill.ids`, 16384 against 4096), on the old path and the pre-change
  binary as well: pre-existing, noted in TODO.md.  With the switch set the output matches the pre-change binary at
  16384 and did not at 4096 (one run; not explained).
- Not run: cold against cached prefix (it splits the prompt into other chunk lengths, so the point above covers it).

## Verification

| Check | Pass |
|---|---|
| Parity test: new path against an FP32 reference, each type, odd row counts | error no worse than `mmq` |
| Same prompt at two chunk lengths | identical bits |
| Prompt logits against llama.cpp on the same GGUF (`/v1/completions`, same token ids) | no worse than now |
| Greedy replies old against new, then cold prompt against cached prefix | differences explained |
| `ctest -R mistral5` against KNOWN_FAILING_TESTS.md | no new failures |
| `bench.py` code, prose, code-25k, alternating old/new/new/old | read faster, decode within noise |
| Start log / peak VRAM | expert slots about unchanged |

Keep it on by default only if `code-25k` prompt read gains at least 5%.

## Risks

- Not bit-identical to the int8 path, so this needs the accuracy rows above, not only speed.
- Short chunks and the prompt tail may lose to dequant cost (size threshold from Phase 0).
- The estimate assumes `gemm16` holds its rate on these shapes; Phase 0 tests that first.
