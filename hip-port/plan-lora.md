# LoRA for Qwen4 (qwen4exp)

Use upstream's `--adapter` (`"adapter"` in a model entry): [docs/configuration/adapters.md](../docs/configuration/adapters.md).
This branch's own `--lora` side path (commit 152ed5c64) was dropped when upstream's feature arrived, 2026-12-28.

## `pilot_lora_v1` adapters

PEFT loading reads them as they are.  Put the file in a folder of its own, named `adapter_model.safetensors`, beside an
`adapter_config.json` with the rank and alpha from the file's header:

    {"peft_type": "LORA", "r": 32, "lora_alpha": 32}

Checked on CUDA (RTX 5060 Ti, `Qwen4-35B-A3B-IQ4_XS`, the Kimi-K3 distill adapter, 5 prompts): the PEFT folder and a
llama.cpp-layout GGUF with the GDN value heads reordered gave the same tokens and log-probabilities.  **Not run on HIP.**

## Why not merge into the weights

The updates are about 0.1% of the size of the weights they change, too small to survive storage.  Measured on the
UD-IQ4_XS GGUF with the reference quantizers, all 250 matrices of each of four adapters:

| Merged and stored as | Result |
|---|---|
| Q8_0 (`ssm_out`, QSA, shared expert) | 3-6% of the update kept (`ffn_down_shexp` 20-27%) |
| Q5_K (`attn_qkv`, `attn_gate`) | requantizing alone adds 9-12 times the update as noise |
| BF16 (4 matrices, one adapter) | error 0.4-1.5 times the update |
