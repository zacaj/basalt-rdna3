# Mistral 5 Nano pack

The pack (`Mistral-5-Nano-Preview-MXFP4.basalt`) is built from Mistral's consolidated release alone
([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`, Mistral 5 Ecosystem Open-Weight License): `consolidated-*.safetensors`,
`params.json` and `tekken.json`. The MTP drafter's block is in the release. [checkpoint_mistral5.py](../../tools/convert/checkpoint_mistral5.py)
is what `convert.py --checkpoint` runs on a directory that holds `params.json` and `tekken.json`; `--drafter` and `--head`
do not apply.

The built pack is on Hugging Face:

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

To convert it yourself:

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --local-dir Mistral-5-Nano-Preview
python3 tools/convert/convert.py --checkpoint Mistral-5-Nano-Preview \
  --out Mistral-5-Nano-Preview-MXFP4.basalt --workers 16
```

`--no-vision` leaves the image encoder out; `--name` sets the name the API reports. The conversion reads the release once,
holds no tensor whole, and takes a few minutes on a machine with enough cores and a fast disk.

## What the file holds

The model has 72 blocks (32 DeltaProduct mixers, 8 sparse attention, 28 MoE and 4 dense MLP) and the MTP block.

| Part | Format |
| --- | --- |
| Routed experts of the 28 MoE layers and the MTP block (512 a layer, top 10, hidden 3,072, expert width 4,096, latent 768) | MXFP4, the release's bits, packed unchanged |
| Sparse attention projections, indexer queries | MXFP8 under the release's own block-32 scales |
| Shared experts, dense MLPs, MTP input projection | MXFP8 under the release's own block-32 scales |
| DeltaProduct mixer projections | MXFP8, the smallest power-of-two scale per 32 values |
| Output head | MXFP8, the smallest power-of-two scale per 32 values (the drafter screens with a 2-bit copy of its rows made at load; the main model verifies, in one-request windows through a 2-bit copy of the whole head where the card has room) |
| Token embedding, routers, latent projections, decay and beta projections, indexer keys and head weights | BF16, as stored |
| Norms, short convolutions, decay terms, residual streams' read, write and retain logits, router biases | F32 |
| Vision tower, merger and adapter | BF16, as stored |

## Sections

- `experts`, `experts.layout`: the routed experts of the 28 MoE layers and of the MTP block (last), 512 to a layer, one MXFP4
  (ggml type 39, 17 bytes per 32 values) blob per expert in `[up | down]` order (there is no gate matrix), packed bit for bit
  from the release's E2M1 nibbles and UE8M0 block scales. `experts.layout` has one `layer gu_type d_type offset blob_bytes`
  line per layer after a header line.
- `gguf`: every other tensor under Basalt's `mistral5` names, each in one form (`meta.tensors` gives type, shape, size and how
  it was made):
  - MXFP8 (type 46, four UE8M0 scales then 128 E4M3 codes per 128 values), rounded once from BF16: under the release's
    own block-32 scales for the sparse attention's projections, the indexer's queries, the shared experts, the dense MLPs and
    the MTP input projection (`mxfp8_release`); under the smallest power-of-two scale per 32 values that brings the largest
    magnitude within 448 for the DeltaProduct projections and the output head (`mxfp8_own`).
  - BF16 as stored: the token embedding, the routers, the latent projections, the decay and beta projections, the indexer's
    keys and head weights, and the vision tower, merger and adapter.
  - F32: norms, the short convolutions, decay terms, the residual streams' read, write and retain logits, router biases.
- `tokenizer/*`: the vocabulary, merges, token types and a tokenizer file, from `tekken.json` (the byte-level ranks as
  merges; the 1,000 control tokens first).
- `meta`: the model's settings from `params.json` (`gguf_kv`), the tensor table, the sources (file names, sizes and a
  fingerprint of each shard), the hashes of `params.json` and `tekken.json`, and the license.

There is no `vision/mmproj` section: the image encoder's tensors (`v.*`) are in `gguf`, and the engine stages them from there.
How each tensor rounds and what it costs in quality: [precision](../precision/mistral5.md).

## Verify

```sh
python3 tools/convert/convert.py --verify Mistral-5-Nano-Preview-MXFP4.basalt --checkpoint Mistral-5-Nano-Preview --workers 16
```

reads the pack back against the release it was built from and writes nothing: every section's SHA-256, the sources and the
two JSON files against `meta`, the tensor table against the converter's plan of the release, every expert and every tensor
repeated from the release (the roundings are deterministic) and compared byte for byte, the experts layout, and the
tokenizer sections. It exits 0 when everything agrees. `tools/convert/test_checkpoint_mistral5.py` converts and verifies a
small synthetic release and shows that a flipped byte in any section kind is refused.

## Thin pack from a NemoChonk GGUF

```sh
python3 tools/convert/convert.py --gguf NemoChonk-Nano-95B-A7B-....gguf [--gguf mtp-NemoChonk-....gguf] --thin --no-vision --out NemoChonk-thin.basalt [--external-path relative|abs]
python3 tools/convert/convert.py --verify NemoChonk-thin.basalt --gguf NemoChonk-Nano-95B-A7B-....gguf [--gguf mtp-NemoChonk-....gguf]
```

A GGUF of architecture `nemochonk` (a community quantization of this model: Q3_K, Q4_K, Q5_K, Q6_K and IQ3_XXS) is turned into a pack
that reads the GGUF in place, as [Qwen4's thin packs](../model-file.md#thin-packs-read-the-gguf-in-place) do. The pack holds the
tokenizer, `experts.layout`, a `gguf` section of the small tensors the converter has to compute, and `meta`: 0.18 GiB for the 95B
model (measured on the Windows build; the conversion takes about 3 s). It has no `experts` section. The engine loads these packs
(`basalt serve --model NemoChonk-thin.basalt`): the trunk and the experts are read from the GGUF into the card and the RAM tier,
the prompts run through the decode windows.

- **In the pack** (F32 or BF16): norms, the residual ports, the convolution, `A_log`, `dt_bias`, the router (rounded to BF16), the
  indexer (`idx_*`) and the BF16 `gdp_ab`. They are made from the GGUF as follows. The GGUF stores the ports after their
  activation (read = sigmoid(logit), write = 2 sigmoid(logit), the retention on the diagonal of `hc_*_mix`) and the pack holds the
  logits, clamped to ±30 where a stored value is exactly 0 or 1. `ssm_a` is -exp(A_log). The indexer's four weight rows are padded to
  16. The GGUF puts the three Householder steps before the heads in the key and value projections, the beta rows and the key and
  value channels of the convolution; the pack has heads first, as the release's pack does, so those rows are reordered.
- **In the GGUF** (`meta.tensors[name].external`): every quantized tensor, as a list of parts, each a run of whole rows of one source
  tensor (`shard`, absolute `offset`, `bytes`, `rows`; `reorder` where the rows are step-major). Concatenated projections
  (`gdp_in` = q, k, v, gate; `attn_qkv`) are several parts of one type; the GGUF uses one type per group in every layer.
- **Experts**: `meta.external.experts.layers[row]` is `[[shard, offset, bytes, type] for gate, up, down]` as in format 1, with the gate role all zeros;
  up and down are the GGUF's two 3-D tensors. An
  expert's blob is its up rows then its down rows (`[up | down]`, no gate), as in the MXFP4 pack. Types per layer here: Q3_K in 12
  layers, IQ3_XXS in 16.
- **Tokenizer**: from the GGUF's own tokens and merges, with `tokenizer.ggml.pre` set to `mistral5` (the GGUF says `tekken-num3`).
  It tokenizes 307 test strings (several languages, digits, emoji, code, random text) to the same ids as the MXFP4 pack's.
- **Constants** the GGUF lacks: `max_forget` 0.1, `activation_clamp` 16, the expert width 4096.
- **MTP drafter**: give the drafter's GGUF as a second `--gguf` (the one with `nextn.*` tensors; one block, BF16 projections, MXFP4
  experts) and the pack names it as shard 1: its block as `mtp.*` (the names of the official pack), its experts as the last row of
  the layout (the bytes equal the official pack's MTP experts), and `mtp.head`, its BF16 output matrix. The engine drafts with
  `--spec 2` or more. Its draft head is the rows of `mtp.head` for the draft vocabulary (`data/draft-vocab/mistral5-mtp.txt`, or
  `--draft-vocab FILE`; a thin pack needs a list), scored whole: no 2-bit screen, no spare rows for tokens the list lacks.
- **Same output with and without drafting?** Not bit for bit, as with any model whose experts spill: an expert on the card and the
  same expert on the CPU agree to float summation order only, and `--spec 2` or more loads the drafter, which leaves the VRAM tier
  smaller, so other experts run on the CPU. The trunk itself gives the same bits in a window of any row count. With the tier frozen
  (`--diag-tier-frozen`) and the same size, drafts of different depth give the same text on most prompts. Debugging aids:
  `BASALT_M5_TRACE=1` logs hashes of each block's streams and of the head's rows by position, `BASALT_M5_NOGRAPH=1` runs every window
  direct so the trace sees them all.
- **Not yet**: vision.

What `--verify` checks (it writes nothing): the shard's size and header fingerprint, the tensor table against a new plan made from the
GGUF, every part, the bytes the pack holds (recomputed from the GGUF and compared), the experts' places and layout, and `gguf_kv`.
`tools/mistral5_gguf_check.py --gguf FILE --pack THIN` compares the pack with a second, independent mapping of the same GGUF
(tensor by tensor, and sampled experts); `tools/mistral5_reference.py --pack THIN` runs the float reference on it.
