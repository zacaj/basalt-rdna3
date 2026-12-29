# Plan: load-time LoRA for Qwen4 (qwen4exp)

Status: **draft, awaiting review**. Target branch: `zac`.

## Goal

`--lora FILE` and `--lora-scale N` (default 1.0). The adapter is merged into the dense weights at startup. Packs and
GGUFs are not modified. Changing adapter means restarting.

## Scope

In:
- qwen4exp, one adapter, one GPU, packs that serve these projections from GGUF blocks (thin or full).
- `pilot_lora_v1` safetensors (the four banyohavlusu23 distills: rank 32, alpha 32, BF16).

Out (each is a startup error, never a silent skip):
- Routed-expert adapters (e.g. hierophant), PEFT and GGUF adapter formats.
- Multiple adapters, per-request switching.
- `meta.dense_i8` packs, TP / multi-GPU, split, other models.

## Targets

| Adapter (`model.layers.N.`) | GGUF (`blk.N.`) | Layers | Type in UD-IQ4_XS |
|---|---|---|---|
| `linear_attn.in_proj_qkv` | `attn_qkv` | 30 | Q5_K |
| `linear_attn.in_proj_z` | `attn_gate` | 30 | Q5_K |
| `linear_attn.out_proj` | `ssm_out` | 30 | check |
| `self_attn.{q,k,v}_proj` | `attn_{q,k,v}` | 10 | Q8_0 |
| `self_attn.o_proj` | `attn_output` | 10 | Q8_0 |
| `mlp.shared_expert.{gate,up,down}_proj` | `ffn_{gate,up,down}_shexp` | 40 | Q8_0 |

`delta = scale * (alpha / rank) * lora_B @ lora_A`. `attn_qkv` and `attn_gate` are views split out of the GGUF's
merged `attn_qkv_gate`.

## Design

- **Hook:** all file reads are deferred to one pass, `place_start` (`load/prompt_split.cpp`). Merge right after it,
  on the matrices `NativeDense` placed: copy a tensor to the host, dequantize, add delta, requantize to the same
  type, copy back.
- Same type and size, so kernels and the VRAM plan do not change.
- **Quantizers:** `ggml_quants` (already vendored and linked). Rows in parallel on the CPU.
- **Code:** new `load/lora.cpp` / `.hpp`: parse the safetensors header (`parse_json`), map names, merge. The math is a
  plain host function so it can be tested without a GPU. No LoRA logic in kernels.
- **Validation before any write:** every adapter tensor maps to a loaded matrix with matching shape; A and B ranks
  agree; no tensor left over.
- **Cache identity:** add the adapter's content hash and scale to `disk_identity_extra` (`serve/session.hpp`), so a
  base-model disk cache is not restored into a LoRA run or the reverse.
- **Flags:** add both to `data/flags.toml` (models = qwen4exp), regenerate with `tools/flags/gen.py`. Server config
  keys follow from that. Resolve relative paths the same way `--control-vector` does.

## Phases

0. **Confirm assumptions** (no engine code):
   - GPU bytes of a `NativeDense` matrix are the GGUF block layout (no repacking or padding).
   - Nothing reads or copies these weights between `place_start` and the merge (tuning, calibration, int8 copies).
   - GGUF row order matches the adapter's, especially q/k/v inside `attn_qkv` (read llama.cpp's converter).
   - Exact type of `ssm_out`.
1. **Merge function and host test:** synthetic Q5_K and Q8_0 matrices; result must match `W + delta` within the
   format's quantization error. Also the name map and each rejection case.
2. **Loader hook, flags, cache identity.** Build in `build-hip`.
3. **Verify on the 7900 XT** (under `llm sh`).
4. **Docs:** flag docs (generated), a short section for the model, `hip-port/TODO.md` / `DONE.md`.

## Verification

- Related tests: `ctest -R <name> --timeout 300` under `llm sh`, compared with `KNOWN_FAILING_TESTS.md`; Python tests
  for the flag table.
- Identity checks use temp 0 with logprobs, drafted and plain.
- No `--lora`: greedy output identical to the current build.
- `--lora-scale 0` (merge runs with a zero delta): measures what requantizing alone changes.
- Weight check: dump a few merged tensors and compare with an independent Python `W + delta` (gguf-py).
- **Update survival:** for each tensor, error of the stored result against `W + delta`, relative to the size of
  `delta`. If Q5_K loses much of it, stop and discuss (see below).
- With an adapter: output differs from base, stays coherent on the `code` prompt, and speed matches base.
- Startup time added by the merge.
- Disk cache: a cache saved without the LoRA is refused with it, and the reverse.

## Risks / open decisions

- **Precision.** Q5_K is coarse and the base is rounded twice. Fallback if too much is lost: store merged Q5_K
  targets as Q8_0. That costs VRAM, changes the memory plan and may change GDN speed, so it is not in version 1.
- **Reference quantizer** is not imatrix-aware, so merged tensors may be slightly worse than Unsloth's originals.
- **Upstream** (`CONTRIBUTING.md`: few user settings) may not take this; assume it stays on `zac`.
