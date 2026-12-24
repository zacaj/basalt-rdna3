# Qwen3.8-27B from GGUF, then as a thin pack (7900 XT)

The thin pack is done (2026-12-24, see DONE.md and docs/model-file.md).

## Findings (2026-12-23, before the port)

- **The dense engine does not build on HIP.** `BUILD_DIR=$PWD/build-qwen35 MODELS=qwen35 ./build.sh -j 12 -- -k 0`
  fails in 13 files; `build.sh`'s default model list has no `qwen35`. What compiles past them is unknown, and so is
  correctness once it links.
  - missing shim names: `core/card_link.cpp`
  - inline PTX asm: `prefill/moe_mxfp8.cu`, `prefill/mx8_dense.cu`, `native_bf16.cu`, `native_mmvq_mx.cu` (+ `_ext.cuh`)
  - also failing: `iq_kernels.cu`, `gdn_window.cu`, `router.cu`, `gqa_attn.cu`, `window_gemm{,_f8,_nvfp4}.cu`,
    `prefill/q8_gemm.cu`
- **Quant types.** Both 27B GGUFs on disk are mixes (IQ1..IQ4, Q2_K..Q8_0), not one type. MMQ has instances for all of
  them, and the dense engine sends every matrix that is not F8 / NVFP4 planes through `mmq_run(l.type)`. So a first
  version needs no new quant kernels: relax `linear_type_error` (`src/models/qwen35/meta.hpp`, test
  `tests/models/qwen35/linear_types_test.cpp`) to what `prefill::mmq::fits` takes. Speed of MMQ for decode is unmeasured.
- **Converter.** No `arch/qwen35.py`; a qwen35 GGUF falls back to qwen4exp's rules. Needed: `token_embd` and
  `ssm_alpha`/`ssm_beta` as BF16 (`form_table` + `--compat-bf16`), the next-n block left out (generalize
  `drop_nextn`), license / default name, no hc8.

## Status (2026-12-23, evening)

- Loader relaxed, `arch/qwen35.py` written, quantized -> BF16 now chunked (the unchunked one took >24 GiB and helped OOM
  the machine; run conversions under `systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0`).
- Phase 1 done: `Qwen3.8-27B-UD-IQ4_XS.basalt` (S980 models folder, 14.9 GiB) converts and `--verify`s (converted
  tensors sit in `gguf`: `Arch.forms_in_gguf`).
- Phase 2 done (2026-12-23): rebased onto `03b672432`.  `basalt generate --kv int8 --greedy` matches llama.cpp token for
  token on the 7900 XT: 24/24 (5-token prompt), 48/48 (2421-token prompt).  Ported for it: `gdn_gating_amd_kernel`, the
  split recurrence in `win_gdn` (no `gdn_alt` on HIP), 32-cell key tiles in `gqa_prompt_i8` (4 warps).
- Speed, unoptimized: prefill ~680 tok/s, decode ~13 tok/s (2421-token prompt).
- `basalt serve` runs single-slot (bench.py: 13 tok/s decode, ~300 tok/s prompt eval on a 26k prompt; llama.cpp on the
  same GGUF: 35 and 720 without MTP).
- Not tested: parallel slots, windows over 16 rows (the split recurrence's limit; needs a drafter),
  `--kv fp16` (its prompt kernel also exceeds 64 KB), `dense_ops_parity` (faults in an earlier, unrelated section).

2026-12-24: phase 3 done (DONE.md): 33 tok/s decode, 660 prefill; matrix-vector decode, native gfx11 attention.

## Phases

0. **HIP build of the dense engine.** Fix or stub the 13 files, only the paths a GGUF-quant pack runs.
   Test: it links; the existing HIP models still build and their parity tests pass (shared files are touched).
1. **Converter.** `arch/qwen35.py`. Test: unit test on a synthetic GGUF; convert the unsloth IQ4_XS file; `--verify`.
2. **Loader and run.** Relax the type check. Test: greedy tokens / logits against llama.cpp on the same GGUF
   (`llm llama`), under the GPU lock.
3. **Speed.** Profile; wire decode to `native_mmvq` (IQ4_XS and the Q types) where it beats MMQ.
4. **Thin pack.** No `meta.external.experts`; the loader reads quantized tensors from the shard.

Out of scope until asked: MTP (the GGUF's next-n block), DFlash2 drafter, vision.
