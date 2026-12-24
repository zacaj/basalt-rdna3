# Gyro (APR trellis) experts for qwen4exp

Source: Strata (`engine/src/kernels/cpu/tq_*`, `kernels/cpu/hadamard.*`, `kernels/cuda/iq_kernels.cu` "APR trellis
types", `tq_lut_i8.cuh`, `third_party/ggml/ggml-common-tq.h`).  Models:
`/var/mnt/S980-A/export/models/Qwen4-35B-A3B-Gyro-{M,L}-noPLE-agentionai.gguf`.

## What the files are
- Routed experts: ggml 144 TQ2_T (M), 148/149 TQP6 gate/up + TQP7 down (L).  128-value blocks `{fp16 d, trellis}`.
- `prism.hadamard.*`: the encoder stored `W' = W diag(s) H128`, so every expert input takes `y = H128 (s*x)` per 128
  values (s: width 2048 for gate/up, 512 for down).  All 40 layers, all three roles.
- Dense: Q8_0.  blk.40: the MTP (next-n) layer, Q4_K/Q5_K experts.  No PLE table (`per_layer_token_embd`).

## Design
- Types keep their ggml ids (144..149; free beside EXL3 160+ and STQ 192+).
- Rotation is pack-wide state (`hadamard.hpp`), set from `meta.gguf_kv` before the expert layout loads.
- CPU experts: port tq_cpu (scalar + AVX2); activations are Q8_0, rotated before quantizing.
- GPU decode: `Fmt<>`/`Split<>` for the six types (int8 codebook, dp4a) in the grouped kernels.  x is rotated and
  q8_1-quantized by one kernel in `native_expert_act_rows`; h likewise inside the SwiGLU pass.
- GPU prefill: dequantize to fp16 and fold the rotation into the weights (`w = s * H w'`), so the GEMM inputs stay.
- Converter: `--ple-gguf FILE` supplies the PLE table; thin pack; MTP sections from an existing MTP pack
  (`--sections-from`).

## Test
1. CPU: rows parity scalar vs AVX2; hadamard round trip.
2. GPU: grouped kernels and dequantizer vs a CPU float reference (random blocks, with rotation).
3. Model: greedy sanity on both packs; reference Strata/llama.cpp output where one can be had.
4. `bench.py` served: code, prose, code-25k.
