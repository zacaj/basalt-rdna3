# Plan: qwen35 (dense engine) prompt products on the 16-bit GEMM (HIP)

Follows [plan-nemo-gemm16.md](plan-nemo-gemm16.md).  Converters and per-format timings: DONE 2026-12-26.

- `chunk_act` / `gemm` (`src/dense/forward_ops.hpp`): a GGUF-quant matrix with a whole number of 256-value blocks a row
  takes FP16 rows and `prefill::gemm16_blocks` (8 MiB weight slices).  By type and width only, never by row count.
- Dense models only (`moe_experts == 0`): qwen35moe shares the engine and has no pack here to test.
- `BASALT_DENSE_PROMPT_MMQ=1` goes back.
- Chunk buffers: `cs.xq` grows to FP16 rows of the widest input, plus the 8 MiB weight slice.
- Checks: ctest, chunk size and start log (VRAM), next-token logprobs against llama.cpp (old and new), `bench.py`
  code / prose / code-25k old/new/new/old.  Keep on by default if the code-25k prompt read gains at least 5%.
- Risk: reads of 17 to a few hundred rows take the chunk path and are slower there on 16-bit (DONE, small rows).

## Result (2026-12-26): off by default (`BASALT_DENSE_PROMPT16=1`)

27B UD-IQ4_XS, 7900 XT, served config.

- Long reads: `code-25k` prompt 752 -> 832 tok/s (+10.7%, old/new/new/old, `bench.py -n 3`); decode unchanged.
- Short reads are much slower: every chunk converts all the weights.  ms for a read, MMQ / 16-bit: 32 rows 98 / 1411,
  256 rows 363 / 1475, 1024 rows 1237 / 1900, 4096 rows 4702 / 4101.  By the two longer points the lines cross near
  2500 rows.  This fails the plan's "on by default" condition, which did not weigh short reads.
- Accuracy against llama.cpp (30 prompts, next token): top-1 30/30 both; mean |dlogprob| 0.044 MMQ, 0.046 16-bit.
- Default output is bit-identical to the binary from before the change.  VRAM with the switch on: 68 MiB more.
- `ctest -R 'dense|gemm16|dequant|gqa_(prompt|window)'`: only `museglimmer_stq_dense_parity` failed (known).

Ways to make it pay, none tried:
- Choose by the chunk's row count.  Full chunks gain and short reads stay as they are, but the two paths round
  differently, so a reply would depend on how much of the prompt was cached.  Needs the user's call.
- Convert the weights inside the GEMM's tile loads, so a short read converts no more than it multiplies.
- Why NemoChonk shows no such cost (short reads equal within noise on both paths, 4096 rows 6% faster) was not
  looked into; it has about a tenth of the dense weights.

## Threshold (2026-12-26): on from 2500 rows (user's call)

`BASALT_DENSE_PROMPT16_ROWS=N` (default 2500, 0: off) replaces `BASALT_DENSE_PROMPT16`.  A chunk of N rows or more takes
the 16-bit GEMM.  ms for a read, MMQ / 16-bit: 1024 rows 1295 / 1959, 2000 rows 2220 / 2525, 2500 rows 2865 / 2808,
3000 rows 3434 / 3323, 4096 rows 4690 / 4105.  With the default, output is MMQ's below 2500 rows a chunk and the 16-bit
build's from 3000 up.  `code-25k` prompt 753 -> 841 tok/s (+11.6%, 0 / 2500 / 2500 / 0).  VRAM: 68 MiB more.
The accepted cost: a row's bits depend on its chunk's length, so a reply to a partly cached prompt may differ from the
cold one (not measured).
