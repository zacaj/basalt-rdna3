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
- Phase 0 done 2026-12-20: Qwen4 UD-IQ3_XXS thin pack built (needs `--compat-bf16`, use `.venv/Scripts/python.exe`), `--verify` OK, serves and answers (pp 158 t/s, tg ~100 t/s on the 5060 Ti, short prompt).
- GGUFs are on the desktop in `/var/mnt/3TB-D/models/`; copy them over. A thin pack names them relative to itself by default, so keep them beside it.

## Out of scope

Vision, peer GPUs, other Mistral 5 sizes.

## Phase 1 findings (kernel survey, read-only)

**Already there (no new kernel needed for decode experts):**
- `native_expert_grouped` (src/kernels/cuda/iq_kernels.cu) has a gateless squared-ReLU path (`L.relu2_cap`,
  `native_expert_gateless`). `GU_FMTS`/`D_FMTS` (iq_kernels_formats.cuh:98-99) list IQ3_XXS (18) and Q3_K (11) for
  gate/up and down. Mistral 5 only needs the `39, 39` passed to `native_expert_layout` replaced by the pack's types.
- The CPU pool does gateless too (`native_fmt_gateless`, native_expert.cpp:319, pool.cpp:401); IQ and K-quant row
  kernels exist (`iq_avx2*`, `kq_avx2*`). Check they take type 18/11 in `native_scales_supported`.
- Trunk: `native_mmvq_supported` accepts 11, 12, 13, 14, 18 (and 30 = BF16), so Q3_K/Q4_K/Q5_K/Q6_K projections
  can use `native_mmvq(type, ...)`.
- Prompt MMQ instances exist for iq3_xxs, q3_k, q4_k, q5_k, q6_k (src/prefill/mmq/instances).

**Gaps (all in mistral5 code or its glue):**
1. `pack.cpp`: expert type check rejects anything but MXFP4 (39); `ExpertLayer` already carries `gu_type`/`d_type`.
   Layout: pack = one blob per expert [up | down]; the GGUF has separate up/down tensors -> thin pack gathers slices.
2. `session_forward.cpp:283` and `experts.cpp:289` hard-code `native_expert_layout(39, 39, ...)`; `prompt.cpp:28,289` the same.
3. Prompt experts (`prompt.cpp:470-510`, `expert_products`) use `mx::Product` with `w_mxfp4 = true` (W4A8 FP8 MMA,
   src/prefill/moe_mxfp8.cu). No IQ3_XXS/Q3_K path there. Options: (a) dequantize each blob to MXFP8/FP16 into staging
   (like qwen4exp's `iq_dequant_gu_f16`) then reuse the product; (b) route prompt chunks through `native_expert_grouped`
   (slower, simplest first); (c) MMQ with relu2 epilogue (largest). Recommend (b) to get correct output, then (a)/(c).
4. Trunk: `model.cpp:187` requires MXFP8 for projections (`kTypeMxfp8 = 46`), `session_forward.cpp:108` calls
   `native_mxfp8_mmvq`; needs a per-tensor type and `native_mmvq(type,...)`. Concatenated projections (qkv etc.) become
   source-range lists. `model.cpp:302` requires BF16 token_embd; GGUF has Q4_K -> `iq_embed_rows` (supports K types).
   Output head Q6_K, indexer BF16 (already supported).
5. `moe_ring.cu` / TierExperts: blob size per layer is no longer constant across layers (Q3_K 12 layers vs IQ3_XXS 16);
   `native_expert_stride` and the tier table need per-layer blob size (pack.hpp already stores `blob_bytes` per layer).
6. `kernels_parity.cpp` and `model.cpp:376` (experts.layout check) assume MXFP4 sizes.
7. Reference (Phase 2): no IQ3_XXS dequantizer in tools/dequant.hpp; `iq_kernels` has the device code to port.

**Not checked yet:** `native_scales_supported(18/11)` on the CPU side; whether gateless grouped decode is exercised
for K-types by an existing parity test; MTP block (BF16 + MXFP4 experts) should keep working unchanged.

## Phase 2 result (reference) - 2026-12-20

`tools/mistral5_reference.py --gguf NEMO.gguf --prompt "..." --generate N` runs the existing torch float forward on the GGUF's
own quants (new: `tools/mistral5_gguf_weights.py`, check: `tools/mistral5_gguf_check.py`). No new dequantizer was needed:
`tools/ggufq.py` already has IQ3_XXS/Q3_K/Q4_K/Q5_K/Q6_K. Needs torch (CPU wheel; the repo `.venv` has none).

Verified against the official MXFP4 pack, tensor by tensor (every mapped tensor same shape; norms, router, indexer, ports,
conv exact; matrices 0.03-0.16 relative = quantization; experts 0.19-0.24). Greedy on `[INST]What is the capital of France?
Answer in one sentence.[/INST]` gives `[THINK]I need respond to user: "What is the capital of France? Answer` (16 tokens, 15 min on CPU).

**Facts the thin-pack format (Phase 3) must handle** (all found by comparing numbers, not shapes):
1. GGUF block = one mixer (40 blocks); pack layer pattern is rebuilt from tensors (ssm_a -> M else *, ffn_down_exps -> E, ffn_up -> -).
2. Householder steps are ordered `[step, head, dim]` in the GGUF and `[head, step, dim]` in the pack: attn_k rows, attn_v rows,
   ssm_beta rows, and the k/v channels of ssm_conv1d. A plain source-range concatenation is wrong for these; they need a row permutation.
3. Ports are stored activated: read = sigmoid(logit), write = 2 sigmoid(logit), hc_*_mix diagonal = 1 - 0.1 sigmoid(-retain_logit);
   hc_head_read = sigmoid(readout). The engine reads logits (or must take the activated form).
4. ssm_a = -exp(A_log). 5. indexer.proj has 4 rows; the pack pads indexer weights to 16 rows. 6. max_forget 0.1, activation_clamp 16
   and the Householder count (rows of attn_k / (heads * 128) = 3) are not in the GGUF metadata.
7. ssm_alpha / ssm_beta are BF16 here (the Qwen GGUF stored the like as Q8_0 and needed --compat-bf16).

## Phase 3 result (thin pack format) - 2026-12-20

`convert.py --gguf NEMO.gguf --thin --no-vision --out X.basalt` (tools/convert/nemochonk_thin.py) writes a 0.18 GiB pack in 3 s;
`convert.py --verify X.basalt --gguf NEMO.gguf` passes (638 tensors in the pack match, 202 external, 28 expert layers) and refuses a
copy with one flipped byte. Format and decisions: `docs/model-file/mistral5.md` ("Thin pack from a NemoChonk GGUF"), `meta.external.format` 2.
Checked against a second mapping (`tools/mistral5_gguf_check.py --pack THIN`): all tensors equal to 4 decimals, experts and embedding
rows bit-identical; the tokenizer gives the same ids as the MXFP4 pack's on 307 strings. `tools/convert/test_nemochonk_thin.py`
covers the pure helpers. `thin_external` moved from convert.py to convert_sources.py (convert.py was at the 1000-line limit).

**Choices made (change them if you disagree):**
- Only F32/BF16 results of a transform live in the pack; every quantized tensor stays in the GGUF as row-run parts. Qwen's format 1 is unchanged.
- Router F32 -> BF16 (the engine takes BF16); ports as logits clamped to +-30 (a stored exact 0 or 1 would be +-inf).
- `nextn_predict_layers` / `nextn_depth` are 0 in the pack: the drafter is in the other GGUF (Phase 5).
- `idx_q` stays BF16 (the release's pack has MXFP8; the engine currently requires MXFP8 there).

**Left for Phase 4 (the engine does not open these packs yet):**
1. `pack.cpp:133-139`: a tensor without `offset` is an error; read `external` parts (shard files named by `meta.external.shards`,
   fingerprint check as `register_external_view` does), and the experts from `meta.external.experts` instead of an `experts` section.
2. `model.cpp`: projections must accept Q3_K/Q4_K/Q5_K/Q6_K (now MXFP8 only), token_embd Q4_K (BF16 only), output Q6_K, idx_q BF16,
   latent down/up and shexp K-quants (BF16 / MXFP8 only). The reorder rule is applied while the host gathers the rows for the upload.
3. Per-layer expert blob type and size (Q3_K vs IQ3_XXS), from `experts.layout`; the gateless grouped kernel already takes both.

## Phase 4 result: the engine runs the thin pack (K-quant trunk, Q3_K / IQ3_XXS experts)

`bin/basalt serve --model NemoChonk-thin.basalt --kv int8 --max-context 8192 --spec 0` loads the 36.7 GiB of experts in ~14-20 s
(RAM tier: 512 of 512 experts per layer; 167 per layer also on the 16 GB card) and answers coherently at ~42-58 tok/s decode.

**What changed**
- `pack.cpp` reads `external` tensor parts and `meta.external.experts`; `Geometry::thin` marks such a pack.
- `model.cpp`: `Mx8` carries a type; projections, latent down/up, shared experts, token_embd (Q4_K) and output (Q6_K) take K-quants
  through `native_mmvq`; k/v rows are reordered on the device (`gather_rows`) instead of by the host.
- Expert tier: thin gather mode (the up/down slices of an expert are read from the shard files into the RAM places); a
  `NativeExpertLayout` per layer (`TierExperts::layout`), because the layers differ in type.
- Prompts run through the decode windows (the tensor-core prompt path takes MXFP8/MXFP4 only).

**Bugs found on the way** (all fixed)
- Three `embed_streams` call sites read the Q4_K table as BF16 (all outputs `<unk>`): one `Session::embed` now.
- A synchronizing trace broke graph capture: `BASALT_M5_TRACE=1` (per-block stream norms on the log) skips while capturing.
- `ExpertTier::learn` read the host copy of the previous window's expert choices without waiting for it. Decode never showed it (the
  host waits for each token's pick), but a thin prompt is back-to-back windows: "router returned a bad expert id (1536 ...)".
  Now an event after the read-back (`log_ev`) is waited on, and the device log starts at -1. Reproduced by three one-token completions
  then a chat request; it passed with the trace on (the trace synchronizes), which is what gave the race away.

**Validation** (RTX 5060 Ti 16 GB, 64 GB RAM): trunk, embeddings and experts against the CPU float reference to ~1% per block;
12-prompt chat stress (918-token prompt included) ok twice; the one-token + chat repro ok; the official MXFP4 pack still loads and
answers the same question correctly. Converter tests: 7 ok. Not run: the full `python tools/check` / ctest suite.

**Limits (for later phases)**
- No MTP / `--spec>=2` (Phase 5), no head screen or draft head for thin packs.
- Prompt speed is decode-window speed (16 rows per window), not tensor-core speed.
- CUDA only; the HIP port is Phase 6.

## Phase 5 result: MTP from the drafter's GGUF

`convert.py --gguf TRUNK --gguf mtp-....gguf --thin` makes `NemoChonk-thin-mtp.basalt` (0.19 GiB, 11 s; `--verify` with both GGUFs: 0 problems).
The drafter's GGUF is shard 1: its block is `mtp.*` (the official pack's names, BF16 projections read in place), its MXFP4 experts the
last row of the layout (raw bytes equal the official pack's MTP experts: checked on experts 0, 7, 300), and `mtp.head` its BF16 output
matrix. `basalt serve --model NemoChonk-thin-mtp.basalt --spec 4` loads (29 expert layers, 38.5 GiB RAM tier) and drafts.

**Engine:** the refusal of `--spec>=2` for thin packs is gone; the draft head is the 2064-row list of `mistral5-mtp.txt` read from
`mtp.head` into a 12 MiB BF16 copy and scored whole through `native_mmvq` (no 2-bit screen, no spare rows, so no `draft_ctx`);
the drafter's token embeddings go through `Session::embed_plain` (the Q4_K table).

**Measured** (RTX 5060 Ti 16 GB, 6 chat prompts, 160 tokens, temperature 0): drafts accepted 38-49 of 47-57 per request (about 75-90 %).
Decode 43-56 tok/s with `--spec 4` and 43-56 tok/s with `--spec 0`: **no speed-up** on this card, because a 5-row window reads more
experts from RAM than a 1-row one and the RAM tier is the limit.

**"Same greedy tokens at `--spec 4` and `--spec 0`" does not hold bit for bit, and the cause is not the drafter.** Findings (thin pack,
6 chat prompts, 160 tokens, temperature 0, RTX 5060 Ti; the official MXFP4 pack behaves the same way):
- The trunk is row-count invariant: a token's residual streams after all 44 blocks are bit-equal in a 1-row, a 4-row and a 16-row window
  (`BASALT_M5_TRACE=1 BASALT_M5_NOGRAPH=1`, per-row hashes; two fresh launches also agree on all 152 windows of a 150-token run).
  PDL and graph replay are not the cause either: `--spec 0` equals itself and a no-PDL run on all six prompts.
- A routed expert on the card (GPU kernel) and the same expert in RAM (CPU pool) agree to float summation order only (the contract of
  `native_expert_parity_cpu`; `docs/architecture/continuous.md` says the same for spilled tiers). Where each expert runs changes the
  low bits: the same prompt with a 62-expert VRAM tier instead of 153 differs from the first MoE block of the first window.
- `--spec 4` loads the drafter (its weights, a 29th expert layer), so its VRAM tier is smaller (153 experts a layer against 167 at
  `--spec 0`): a different placement from the first prompt token (the position-30 residuals differ at block 6), then near-ties flip.
- With the tier frozen (`--diag-tier-frozen`) and the same size, `--spec 2`, `3` and `4` agree on 5 of 6 prompts each (0 of 6
  before). The rest is run-to-run noise: frozen `--spec 4` against a repeat of itself also differs on 2 of 6 (when the initial copies
  land; not traced further).
So the claim: drafting is correct (acceptance 75-90 %, the window verifies every token) and the output is greedy for the placement
that run had; equal output needs equal expert placement. An earlier note here blamed the 5-row window's summation order: wrong.
Debugging aids kept: `BASALT_M5_TRACE=1` (per-block stream hashes by position, and the head's hidden-state and logits hashes),
`BASALT_M5_NOGRAPH=1` (every window direct, so the trace sees them all).

**Limits:** CUDA only; a thin pack needs a draft vocabulary list; no vision.

## Phase 6 first run (7900 XT) - 2026-12-22

- Pack and GGUFs: `/mnt/S980-A/export/models/NemoChonk-thin-mtp.basalt`; config `~/bin/basalt/configs/basalt-nemochonk.json`.
- Fixed: SIGSEGV at start (`Mistral5Model::prompt_room` read the prompt path a thin pack does not have). `restore_tier` moved
  from `PromptPath` to the model; `began()` calls guarded.
- `--spec 0` works: capital-of-France reasoning matches the CPU reference, four test prompts correct, decode ~96-104 tok/s,
  2290-token prompt 419 tok/s, load ~10 s with the GGUF in page cache (~90 s cold).
- Fixed: `--spec 4` exited after the first token (`the draft head's pick needs thread-block clusters`; the server's log shows
  only teardown lines, the cause is the protocol's `ERR` line). New `sample_greedy_top_prob_block` (one block per token), used
  by Mistral 5 when the cluster kernel cannot run. No parity test for it yet.
- Fixed: corrupted output (worst at `--spec 4`, also silently wrong at `--spec 0`). A race on `w.xq`: `moe_finish` quantized a
  thin pack's latent up-projection into it, on the expert side stream, while the mixer on the main stream used it. It now uses
  `w.exq`, as the down-projection already did. The experts themselves were right (every GPU and CPU pair checked). The code
  is shared with CUDA, so the NAS likely had it too (not tested). How it was found: `BASALT_M5_TRACE=1 BASALT_M5_NOGRAPH=1`,
  each block's norm against a run with few experts on the card (`--expert-cache 320`).
- After the fix, full tier: blocks within 0.8 % of that baseline; four prompts give the same text at `--spec 0` and `4`;
  decode ~103 tok/s at spec 0, ~137-148 at spec 4 (53-67 % accepted), ~410 tok/s prompt.

## Chunked prompt path for thin packs (2026-12-22)

Thin packs now use `PromptPath` (they read prompts in 16-row decode windows before). Chunking, passes and the staging of
off-card experts are shared with the MXFP4 path; the products go through llama.cpp's MMQ (`prompt.cpp`: `mmq_dense`,
`mlp_thin`, `experts_thin`). H is held in slices: 2,048 rows for the dense MLPs, 16,384 (row, expert) pairs for experts.

`BASALT_M5_CHUNK=N` caps the chunk (default 16384), for comparing sizes. code-25k on the 7900 XT, two runs each:

| Read | tok/s |
|---|---|
| decode windows (before) | 384 |
| 4k chunks | 1646-1660 |
| 8k chunks | 1690-1734 |
| 16k chunks | 1825-1840 |

Checked against the window path: code-25k and a 22k-token chat give identical greedy text; follow-up turns reuse the cache
and recall their facts. Not checked: pictures, `--parallel` > 1, MXFP4 packs, the repo's tests.
