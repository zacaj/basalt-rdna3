<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

A fork of [Basalt](https://github.com/jesdga95/basalt), a local inference engine for large language models, ported to AMD RDNA3 cards (Radeon RX 7900 XT, gfx1100) on Linux through HIP/ROCm. Upstream targets NVIDIA Blackwell. This fork adds the HIP backend and the per-model kernels it needs. Everything here is tested on one 7900 XT.

Speed against Strata (the other local engine on this card) is in the table below and [Performance](#performance).

## Status on the 7900 XT

Speeds in tok/s, measured 2026-12-25 (265K CPU): 600 generated tokens on the `code` prompt with each model's usual drafter, and the cold read of a 25k-token prompt. Drafted speed depends on the prompt; `prose` runs 15-35% slower.

| Model | Architecture | Tested on | Issues | code | 25k read | Strata code | Strata read |
|---|---|---|---|---|---|---|---|
| Qwen3.8 Flash-Next | `qwen4exp` | IQ3_XXS + MTP | replies can differ with draft width (experts run on the CPU) | 100 | 2300 | 100 | 2400 |
| Qwen4-35B-A3B | `qwen4exp` | IQ3_XXS, IQ4_XS, EXL3, Gyro-M/L, Q5_K_M + MTP | DFlash2 runs but is mostly slower than MTP | 190 | 3900 | 150 | 3400 |
| DeepSeek V4.1 Flash | `deepseek41` | 128G packs | | 38 | 640 | | |
| Mistral 5 Nano | `mistral5` | APEX-I-Mini (K-quant trunk, IQ3 experts) + MTP | KV can stay in host memory (`--kv-resident host`); 2 slots work | 120 | 1900 | | |
| Muse Glimmer 1.5 (30B dense) | `museglimmer` | meta's INT4-Q4_K GGUF + DFlash 2 | slow prefill; vision by graft; IQ3_XXS is 2.4 GiB smaller but slower; drafted replies differ from undrafted | 80 | 690 | 65 | 550 |
| Inkling 2 Mini | `inkling2` | unsloth UD-IQ3_XXS GGUF + DFlash2 drafter | vision and NVFP4 / FP8 K/V untested | 114 | 2100 | 105 (SQ-15) | 2100 |
| Qwen3.8-27B (dense) | `qwen35` | unsloth IQ4_XS GGUF + DFlash2 (`llm basalt qwen38-27b`) | 33 without drafting (llama.cpp 35); no MTP; 2 slots work | 72 | 740 | | |

Other architectures (`hy4flash`, `ernie55`, `gemma4`, `glm5next`) are untested.

Open bugs and missing pieces are tracked at the top of [hip-port/TODO.md](hip-port/TODO.md). Test status is in [hip-port/KNOWN_FAILING_TESTS.md](hip-port/KNOWN_FAILING_TESTS.md).

## Limitations

- `int8` is the K/V format used and tested; see [Running](#running) for the others
- Greedy replies are not always the same with drafting on: Muse Glimmer's differ (its fast kernel sums in another order), and where experts run on the CPU (Flash-Next, or any pack that does not fit in VRAM) they can change with the draft width or batching, because the CPU and GPU round differently
- NVFP4 packs are not supported on RDNA3, and the NVFP4 window GEMM is not ported.  Don't see much point to this
- MXFP4/8 support is limited/slow
- One card tested (7900 XT, gfx1100). The two-GPU peer, split and tensor code compiles but has not run.
- Several attention and decode kernels still run on emulated `m16n8k16` MMA helpers or dp4a fallbacks, and are candidates for speedups.


## Download

Each [release](https://github.com/zacaj/basalt-rdna3/releases) holds a prebuilt `linux-x64-gfx1100` archive: the RX 7900 XT, XTX and GRE (only the XT is tested). It is built on Ubuntu 24.04 and does not include ROCm. In the unpacked folder:

```bash
bash tools/hip_rocm_apt.sh --runtime-only   # Ubuntu 24.04: ROCm 10.2 into /opt/rocm/core-10.2, about 2 GB
sudo usermod -aG render,video "$USER"       # GPU access; log in again afterwards
uv sync                                     # the server's Python environment (https://docs.astral.sh/uv/)
bin/basalt serve MODEL.basalt --port 3008
```

The archive includes the converter (`tools/convert/`; see [Models and packs](#models-and-packs), run it with `.venv/bin/python`).

On other distros, install ROCm 10.2 with its hipBLAS and hipBLASLt libraries and set `LD_LIBRARY_PATH` to its `lib` folder. The system needs glibc 2.39 or newer.

A `v*-hip.*` tag (e.g. `v0.11.0-hip.1`, matching the version in `CMakeLists.txt`) publishes a release through `.github/workflows/hip.yml`, after its lint and CPU test jobs pass.

## Requirements

- Linux with ROCm. `build.sh` looks for it at `~/opt/rocm` unless `ROCM_PATH` is set. The build needs the rocWMMA, rocPRIM and hipCUB headers, which AMD's apt packages for 10.2 lack: on Ubuntu 24.04, `tools/hip_rocm_apt.sh` installs ROCm with them, then use `ROCM_PATH=/opt/rocm/core-10.2`.
- An RDNA3 card (gfx1100). Set `HIP_ARCH` to build for another target.
- CMake, Ninja, and [uv](https://docs.astral.sh/uv/) for the server's Python environment.

## Build

```bash
./build.sh -j 8          # configure build-hip/ on first run, then build into bin/
./build.sh --clean-first
```

`build.sh` configures with `BASALT_BACKEND=HIP` and compiles the models named in `MODELS` (default `qwen4exp;deepseek41;mistral5;museglimmer;inkling2;qwen35`; a model engine joins the default once it reaches 40 tok/s on the `code` bench prompt). Other environment variables: `BUILD_DIR`, `ROCM_PATH`, `HIP_ARCH`. The build also runs `uv sync` to create `.venv/`, which the server uses.

C++ changes need a rebuild. Changes under `serve/` only need a server restart.

## Models and packs

A model is one `.basalt` file. Build one from a GGUF with the converter, for example:

```bash
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --out MODEL.basalt
python3 tools/convert/convert.py --verify MODEL.basalt --gguf MODEL-00001-of-0000N.gguf
```

Qwen3.8-27B is converted from the GGUF alone, keeping its quantized weights (verified with unsloth's IQ4_XS):

```bash
python3 tools/convert/convert.py --gguf Qwen3.8-27B-UD-IQ4_XS.gguf --compat-bf16 --no-vision \
    --drafter Qwen3.8-27B-DFlash2-Q8_0-z-lab.gguf --out Qwen3.8-27B.basalt     # --drafter: llama.cpp dflash GGUF or z-lab's directory
bin/basalt serve --model Qwen3.8-27B.basalt --kv int8 --max-context 40000 --port 3008   # what fits on 20 GB with the drafter
```

It runs with `--kv int8` (`fp16` and `k8v5` work too), drafting with the pack's DFlash2 drafter when it has one (33 tok/s without, 72 with, on the `code` prompt); `--max-running 2` works. With `--thin` added to the converter command the pack reads the GGUF in place (2.4 GiB instead of 15 GiB, same output; [thin packs](docs/model-file.md#thin-packs-read-the-gguf-in-place)).

Muse Glimmer is converted from meta's INT4-Q4_K GGUF, or from a smaller GGUF such as unsloth's UD-IQ3_XXS, with meta's DFlash 2 drafter GGUF. Vision is added to a finished pack from the INT4 mmproj GGUF (`--config` is the release's `config.json` and `processor_config.json`), and `--vision dynamic` turns it on:

```bash
python3 tools/convert/convert.py --gguf Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
    --dspark dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --no-vision --out Glimmer.basalt
python3 tools/convert/museglimmer_vision_graft.py --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
    --config Muse-Glimmer-1.5-30B-config --into Glimmer.basalt --undo-dir glimmer-vision-undo
```

A smaller GGUF saves VRAM (IQ3_XXS: 13.0 against 15.4 GiB at 32k context) and matches llama.cpp as closely. The GGUF types Q2_K to Q6_K, IQ1, IQ2, IQ3 and IQ4_XS may be mixed, Q8_0 too, with a Q4_K or BF16 embedding. Without drafting they decode slightly faster than Q4_K (35 against 32 tok/s); drafted they are slower on short contexts (IQ3_XXS 70 / 49 / 64 tok/s on `code` / `prose` / `code-25k`, GSQ-RCO IQ3_S 62 / 51 / 65, Q4_K 82 / 57 / 70; `spec 12`). Prompts read at the same speed.

There is no EXL3 path for Muse Glimmer. An EXL3 release can be run by decoding it to a BF16 GGUF and requantizing that with `llama-quantize --pure` to Q4_K (a second quantization step, so slightly worse than the EXL3 original). `--pure` matters on a 20 GB card: plain `Q4_K` means Q4_K_M, whose Q6_K tensors add 1.2 GiB, too much to fit beside the drafter and the image encoder.

Inkling 2 Mini runs best with incoai's DFlash2 drafter in place of the DSpark drafter: one request at a time, 116 against 114 tok/s on `code` and 88 against 85 on prose; two at once (`max-running` 2), 136 against 131 and 94 against 88 in total. With two requests on prose, drafting off is faster still (118):

```bash
python3 tools/convert/dspark_graft.py --dflash2 Inkling-2-Mini-DFlash2 --config config.json \
    --into Inkling.basalt --undo-dir inkling-dflash2-undo --replace   # --config: the model's config.json
```

Agention's Gyro GGUFs of Qwen4-35B-A3B (trellis-quantized experts, TQ2_T to TQP7, folded by a block Hadamard transform that the engine undoes) run from thin packs. Their `-noPLE` files leave out the per-layer embedding table, so `--ple-gguf` takes it from another GGUF of the model; the MTP drafter comes from an existing Qwen4 MTP pack:

```bash
python3 tools/convert/convert.py --gguf Qwen4-35B-A3B-Gyro-M-noPLE-agentionai.gguf \
  --ple-gguf Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --sections-from Qwen4-35B-A3B-IQ3_XXS-mtp-thin.basalt --thin --compat-bf16 --out Qwen4-35B-A3B-Gyro-M-mtp-thin.basalt
```

To compare expert formats with everything else fixed (dense weights, n-gram table, drafter, tokenizer), give one pack another's routed experts. Experts that the donor reads from a GGUF stay in that GGUF; EXL3 and STQ experts are copied into the new pack:

```bash
python3 tools/convert/convert.py --splice Qwen4-35B-A3B-IQ3_XXS-mtp-thin.basalt \
  --experts-from Qwen4-35B-A3B-EXL3-4.17-mtp.basalt --out Qwen4-35B-A3B-same-exl3.basalt
```

Many of the Hugging Face packs linked in [docs/models/](docs/models/) are NVFP4 builds. This card cannot run NVFP4 packs, so build from the GGUF or BF16 checkpoint instead. [docs/models/models.json](docs/models/models.json) lists the models with their architectures and suggested settings.

## Running

Each config in `configs/` names a pack, a KV format, a context length, a draft length (`spec`), and the port:

```bash
bin/basalt config check configs/basalt-glimmer-q4k.json   # validate the config
bin/basalt doctor --config configs/basalt-glimmer-q4k.json # check GPU, Python env and model files
bin/basalt serve --config configs/basalt-glimmer-q4k.json  # serve on the config's port (3008 in the examples)
```

The server speaks OpenAI- and Anthropic-compatible APIs ([docs/api.md](docs/api.md)). Point the config's `model` at your own pack. Configuration keys are in [docs/configuration/](docs/configuration/).

Settings verified on this card: `kv: int8`, and `spec` for the MTP drafter and for Glimmer's DFlash 2 drafter (`spec: 0` turns drafting off).

Which K/V format: `int8`. It is this fork's default for Qwen4-35B-A3B and Flash-Next (upstream's is `fp16`, which [docs/](docs/) describes); other models keep upstream's default, so set it in the config. On Qwen4-35B-A3B IQ3_XXS against `fp16` (drafting off, `code-25k`):

| `kv` | KLD mean against `fp16` | prompt tok/s | decode tok/s |
|---|---|---|---|
| `fp16` | - | 2990 | 91 |
| `int8` | 0.0076 | 4150 | 95 |
| `nvfp4` | 0.0158 | 2440 | 95 |
| `k8v5` | 0.0086 | 1790 | 89 |
| `k8v4` | 0.0113 | 1520 | 90 |

`nvfp4` is the smallest (about 55% of `int8`'s bytes on Glimmer, 60% on Qwen4), for a context that does not fit in `int8`. `fp8` on Glimmer is within 4% of `int8`'s speed.

## Diagnostics and switches

These environment variables are for diagnostics or for falling back to an older kernel:

| Variable | Effect |
|---|---|
| `BASALT_ROW_HASH=1` | Prints per-row logit hashes, for bit-identity checks of kernel rewrites. |
| `BASALT_DRAFT_TRACE=1` | Prints one line per MTP draft round. |
| `BASALT_NO_FLASH=1` | Turns off the flash attention kernel (Glimmer, every K/V format). |
| `BASALT_GLIMMER_MMQ=0` | Runs the Glimmer prompt read on the older GEMM. |
| `BASALT_GLIMMER_PROMPT16=0` | Keeps the Glimmer prompt read on the int8 (MMQ) products instead of the 16-bit GEMM (used for windows of 256 rows and up). |
| `BASALT_UNION_EMU=1` | Uses the older union prompt-attention kernel (Qwen4). |
| `BASALT_M5_DENSE_MMQ=1` | gfx11, NemoChonk thin packs: the prompt read's dense K-quant products on MMQ, not the 16-bit GEMM. |
| `BASALT_DENSE_PROMPT16_ROWS=N` | gfx11, dense engine (qwen35): prompt chunks of N rows or more run their GGUF-quant products on the 16-bit GEMM (default 2500; 0: none). Shorter chunks are faster on MMQ. The two round differently, so a reply can depend on how much of the prompt was cached. |
| `BASALT_DENSE_MMVQ=0` | Dense engine (qwen35): decode windows use the matrix-matrix kernels for GGUF quants, not the matrix-vector ones. |
| `BASALT_GQA_EMU=1` | int8 prompt attention and causal decode attention on the older emulated kernels (the dense engine and other users of `gqa_attn.cu`). |
| `BASALT_WGEMM_EMU=1` | gfx11: window products against Q8_0 and BF16 matrices (mostly the block drafters') on the older emulated-MMA kernels. |

Profiling uses rocprofv3 on a quiet GPU:

```bash
rocprofv3 --kernel-trace --stats -f csv -d DIR -o TAG -- bin/basalt ...
```

## Testing

- C++: `cd build-hip && ctest`. GPU tests need the card, so run them one at a time. Expected failures are listed in [KNOWN_FAILING_TESTS.md](hip-port/KNOWN_FAILING_TESTS.md).
- Python: `uv sync --group test`, then `.venv/bin/python -m pytest -q` from the repository root.
- Output identity: [tools/greedy_identity.py](tools/greedy_identity.py) compares greedy output with a previous build. `--diag-batch-check` compares batched windows with each slot alone (use a fixed `--expert-cache` where the experts do not all fit in VRAM).
- Quality: [tools/quality_suite/](tools/quality_suite/) and [tools/ppl_gate.py](tools/ppl_gate.py).

## Credits

- **Upstream:** [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors).
- **RDNA4:** [Basalt](https://github.com/losingle/basalt) by `losingle`.
- **Strata:** Basalt includes code from Strata (MIT), see [CONTRIBUTING.md](CONTRIBUTING.md#license).

## License

MIT, see [LICENSE](LICENSE).
