# Thin Mistral 5 (Nemochunk) packs with native IQ3 / K-quant weights

Status: handoff draft (2026-12-19). No Mistral 5 code has been changed yet.

## Goal

Run `NemoChonk-Nano-95B-A7B-Uncensored-APEX-I-Mini-mudler.gguf` plus `mtp-NemoChonk-Nano-95B-A7B-Preview-mudler.gguf`
through a thin pack (GGUFs read in place, no second copy of the weights), with the weights run in their own quant types.
End state: on HIP (7900 XT). Order: CUDA first on the NAS (5060 Ti, **native Windows build**, not WSL), then the HIP
port on the desktop.

Decided: no re-encoding to MXFP4/MXFP8 (neither works on HIP, and it rounds twice). v1 is text + MTP, no vision.

## Starting point

- Branch: `zac-on-upstream` on the fork (or `zac` once it has been promoted). Needs `f575cfb27` (Qwen4 thin packs).
- Read `docs/model-file.md` "Thin packs" and `docs/models/mistral5.md`, `docs/model-file/mistral5.md`.
- Thin pack code to follow: `tools/convert/convert.py --thin`, `src/core/model_file.cpp`, `src/core/expert_gather.cpp`.
- Mistral 5 today: `tools/convert/checkpoint_mistral5.py` (safetensors only), `src/models/mistral5/`.
  `pack.cpp` rejects expert types other than MXFP4; `model.cpp` requires MXFP8 for the projections.

## What the GGUFs hold

`general.architecture` is `nemochonk`; the engine's arch is `mistral5`. `tools/gguf_reader.py` reads the headers.

| Part | Main GGUF | Pack today |
| --- | --- | --- |
| Routed experts, 28 layers, separate up/down `[768,4096,512]` | Q3_K (12 layers), IQ3_XXS (16) | MXFP4 |
| `attn_q/k/v/gate/output` (GDP and attention) | Q3_K, Q4_K | MXFP8 |
| Shared experts, latent down/up | Q4_K, Q5_K | MXFP8, BF16 |
| Dense MLPs (4 layers) | Q5_K | MXFP8 |
| Token embedding, output head | Q4_K, Q6_K | BF16, MXFP8 |
| Indexer k and q | BF16 | BF16, MXFP8 |
| Norms, decays, `ssm_conv1d`, router, residual logits | F32 | F32, router BF16 |

The MTP GGUF is one block in BF16 with MXFP4 experts (41 `block_count`, `nextn_predict_layers` 1).

- Tensor names differ (`ssm_alpha`/`ssm_beta` = decay/beta, `hc_*` = residual streams, `indexer.proj` = head
  weights). Build the mapping from llama.cpp naming and check every shape. Also check router type and bias semantics.
- The pack concatenates some matrices (GDP q/k/v/gate, attention qkv, conv). Quantized rows are independent, so a
  tensor can be a list of source ranges. `attn_k [3072,9216]` and `attn_v [3072,4608]` look already concatenated
  per role in the GGUF.
- `block_count` is 40: the GGUF folds each MoE sublayer into its mixer's block index.

## Phases

Stop and report after each.

0. **Baseline.** Windows CUDA build of the branch with `qwen4exp` and `mistral5`. The branch carries HIP-port
   changes and the thin-pack code has never been built on Windows or CUDA. Test: a Qwen thin pack loads and answers;
   `mistral5_kernels_parity` passes.
1. **Survey (read-only).** Which existing IQ3_XXS / K-quant kernels (decode trunk, grouped experts, prompt MMQ, CPU
   pool) fit Mistral 5's shapes: no gate matrix, squared ReLU, latent 768, expert width 4096, concatenated
   projections. Write the gaps here before coding. Prefer kernels that already run on HIP.
2. **Reference.** No llama.cpp checked on the desktop knows `nemochonk`. Options: official MXFP4 pack
   (`jesdga/Mistral-5-Nano-Basalt`, 55 GiB; proves the Windows setup, but its weights differ from the abliterated
   GGUF), and a slow CPU float forward over dequantized GGUF tensors for layer-by-layer comparison. `dequant.hpp`
   has no IQ3_XXS dequantizer.
3. **Thin pack format** for this arch: two GGUF shards, name mapping, concatenations, tokenizer from the GGUF
   (the converter builds it from `tekken.json` today). Include `--verify`.
4. **Trunk in K-quants**, then **experts in IQ3_XXS / Q3_K** (decode, then prompt, then CPU rows).
5. **MTP** from the second GGUF. Test: same greedy tokens with `--spec 4` and `--spec 0`.
6. **HIP port** (desktop). The remaining NVIDIA-only pieces (sparse attention's block-scaled FP8 MMA, TMA/mbarrier in
   `ops.cu`, FP8 key/value cache) have no AMD version; see `hip-port/KNOWN_FAILING_TESTS.md`.
7. **Docs and changelog.**

## Machine notes (NAS)

- 64 GB RAM. WSL is capped at 40 GB and normally runs `llama-server`; shut WSL down before large runs.
- Mistral 5 keeps every routed expert in page-locked RAM: about 34 GiB for this GGUF, minus what fits on the card.
- `C:` had 42 GB free on 2026-12-19: not enough for the GGUFs (about 45 GB) or the official pack. Pick another drive.
- GGUFs are on the desktop in `/var/mnt/3TB-D/models/`; copy them over. A thin pack stores their absolute paths.

## Out of scope

Vision, peer GPUs, other Mistral 5 sizes.
