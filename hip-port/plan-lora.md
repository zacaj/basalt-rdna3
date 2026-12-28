# LoRA for Qwen4 (qwen4exp), as a side path

Status: built and checked on CUDA (RTX 5060 Ti), 2026-12-28. **Not built or run on HIP.** Branch `zac`.

`--lora FILE` and `--lora-scale N` (default 1). Every product with an adapted matrix becomes

    out = W x + s B (A x)        s = N * alpha / rank

`W`, the packs and the GGUFs are not changed. Changing adapter means restarting.

## Use

    python tools/convert/lora.py ADAPTER.safetensors --base MODEL.gguf -o ADAPTER.gguf
    basalt serve --config ... with "lora": "ADAPTER.gguf" in the model entry

## Why not merge into the weights

The updates are about 0.1% of the size of the weights they change, too small to survive storage. Measured on the
UD-IQ4_XS GGUF with the reference quantizers, all 250 matrices of each of four adapters:

| Merged and stored as | Result |
|---|---|
| Q8_0 (`ssm_out`, QSA, shared expert) | 3-6% of the update kept (`ffn_down_shexp` 20-27%) |
| Q5_K (`attn_qkv`, `attn_gate`) | requantizing alone adds 9-12 times the update as noise |
| BF16 (4 matrices, one adapter) | error 0.4-1.5 times the update |

## Scope

One adapter, the layers on one GPU, packs that serve the adapted projections as GGUF blocks.

Startup errors: `meta.dense_i8` packs (`Qwen4-35B-A3B-NVFP4.basalt` is one), gpu-mode split and tensor, a file that
is not a qwen4exp BF16 adapter. The prompt split stays off. Not built: routed-expert adapters, several adapters,
per-request switching, other models.

## Where it is

- `tools/convert/lora.py`: `pilot_lora_v1` safetensors to llama.cpp's LoRA GGUF layout, V-head reorder included.
  Checked against llama.cpp `dc255f2`: 440 of 440 tensors of each of four adapters identical through its converter,
  and `ssm_out`'s 60 identical to its column reorder applied to A.
- `src/kernels/cuda/lora.cu`: the kernel, and a registry keyed by a matrix's device pointer.
- `src/models/qwen4exp/load/lora.cpp`: reads the GGUF and attaches each pair to its projection.
- Hooks: `native_mmvq` (all unfused decode and verify products) and `Gemm::native` / `native_bf16` (the prompt path,
  which adds in FP32 before its one rounding to BF16: adding to a rounded row would drop most of the update).
- Fused kernels read a matrix's blocks themselves, so they are off for an adapted matrix: `dense_tc` and
  `dense_tc_pair`, the mid chain, `native_shexp_q6k`. **A new fused path needs the same `lora_of` gate.**
- Disk conversation cache identity: `lora <file hash> <scale>`.

## Checked (UD-IQ4_XS-mtp-thin, Kimi-K3 adapter)

Compared with `--reproducible`, `adapt-swaps 0` and a fixed `--expert-cache`. Without the fixed cache size, two runs of
one binary differ: the slot count follows free VRAM, and CPU and GPU experts round differently.

- No `--lora`: tokens and logprobs identical to the previous build (5 requests).
- Drafted equals undrafted bit for bit, at scale 1 and 4.
- Two requests at once equal one at a time.
- Prompt path against reading the prompt through decode windows: logprob differences of the same size with the
  adapter at scale 4 as without one (0.011 and 0.0065 mean on the one long prompt).
- `tests/kernels/lora_parity.cpp`: the kernel against a double reference, and `native_mmvq` with an adapter attached.

## Speed

Adapter at scale 0 (same text, same kernels as scale 1) against no adapter, ABBA:

| | No adapter | Adapter |
|---|---|---|
| Drafted decode, tok/s | 119.1 / 118.4 | 115.7 / 112.2 |
| Undrafted decode, tok/s | 64.1 / 63.1 | 62.5 / 64.0 |
| Prompt, 3.3k tokens, tok/s (mean of 4) | 2045 | 1954 |

One prompt set of five requests: a small sample. A kernel launch costs about 11 us on this Windows machine and the
side path adds about 250 a token, so fewer launches (one for matrices that share x) is the next gain, if wanted.

## Left

- HIP: build, `lora_parity`, the drafted-equals-undrafted check, speed.
- Not run: a disk cache saved without an adapter and reopened with one; a prompt long enough for several chunks.
- Do the adapters matter? Compare answers in evals.
- `dense_i8` packs.
