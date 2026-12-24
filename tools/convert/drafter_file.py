"""--for-pack PACK.basalt --out FILE: a drafter-only file for the engine's --drafter-file, made to run beside PACK (or any
pack of the same model) in place of the drafter that pack carries.  PACK is read for the model's widths; nothing of it is
changed or copied.

  --drafter DIR          z-lab's DFlash 2 drafter directory (model.safetensors, config.json): the `dflash2` section
                         (--drafter-q8 on a GPU without NVFP4, as with --into)
  --drafter FILE.gguf    the same drafter as llama.cpp's `dflash` GGUF: its tensors decoded to BF16, then as above
  --mtp-source DIR       the MTP draft layer's BF16 tensors from `mtp_fetch.py fetch`: the `mtp/*` sections
                         (--mtp-dense and --draft-vocab as when converting a pack)
"""
from __future__ import annotations

import contextlib
import json
import math
import multiprocessing
import struct
from pathlib import Path

import numpy as np

import model_sections as S
from dflash2_attach import SECTION, dflash2_record, die, staged_file, write_section

# llama.cpp's names for the drafter's tensors -> the HF names the engine reads
GGUF_TOP = {
    "fc.weight": "fc.weight", "output_norm.weight": "norm.weight", "enc.output_norm.weight": "hidden_norm.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}
GGUF_LAYER = {
    "attn_norm.weight": "input_layernorm.weight", "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight", "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight", "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight", "attn_conv_base": "attention_conv.base_kernel",
    "attn_conv_proj.weight": "attention_conv.kernel_projection.weight", "ffn_conv_base": "mlp_conv.base_kernel",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
}


def hf_name(name: str) -> str | None:
    if name.startswith("blk."):
        _, layer, rest = name.split(".", 2)
        return f"layers.{layer}.{GGUF_LAYER[rest]}" if rest in GGUF_LAYER else None
    return GGUF_TOP.get(name)


def decode(kind: str, raw: np.ndarray, n: int) -> np.ndarray:
    """A GGUF tensor's n values as float32."""
    if kind == "F32":
        return raw.view(np.float32)
    if kind == "F16":
        return raw.view(np.float16).astype(np.float32)
    if kind == "BF16":
        return S._bf16_to_f32(raw.view(np.uint16))
    if kind == "Q8_0":
        b = raw.reshape(n // 32, 34)
        return (b[:, 2:].view(np.int8).astype(np.float32) * b[:, :2].view(np.float16).astype(np.float32)).reshape(-1)
    if kind == "Q4_0":   # a block: fp16 scale, 16 bytes whose low nibbles are values 0..15 and high nibbles 16..31
        b = raw.reshape(n // 32, 18)
        q = np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], axis=1).astype(np.float32) - 8
        return (q * b[:, :2].view(np.float16).astype(np.float32)).reshape(-1)
    die(f"a {kind} drafter tensor is not read; F32, F16, BF16, Q8_0 and Q4_0 are")


def to_bf16(x: np.ndarray) -> bytes:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()   # nearest, ties to even


def gguf_config(kv: dict) -> dict:
    """The config.json dflash2_record reads, from a `dflash` GGUF's metadata."""
    if kv.get("general.architecture") != "dflash":
        die(f"a --drafter GGUF has architecture dflash, this one {kv.get('general.architecture')!r}")

    def need(key: str):
        if kv.get(key) is None:
            die(f"the drafter GGUF has no {key}")
        return kv[key]

    layers = int(need("dflash.block_count"))
    pattern = kv.get("dflash.attention.sliding_window_pattern") or [True] * layers
    return {
        "architectures": ["DFlash2DraftModel"],
        "num_hidden_layers": layers,
        "hidden_size": int(need("dflash.embedding_length")),
        "intermediate_size": int(need("dflash.feed_forward_length")),
        "num_attention_heads": int(need("dflash.attention.head_count")),
        "num_key_value_heads": int(need("dflash.attention.head_count_kv")),
        "head_dim": int(need("dflash.attention.key_length")),
        "rope_theta": float(need("dflash.rope.freq_base")),
        "rms_norm_eps": float(need("dflash.attention.layer_norm_rms_epsilon")),
        "is_causal": bool(kv.get("dflash.attention.causal", False)),
        "sliding_window": int(need("dflash.attention.sliding_window")),
        "layer_types": ["sliding_attention" if s else "full_attention" for s in pattern],
        "dflash_config": {
            "block_size": int(need("dflash.block_size")),
            "conv_kernel_size": int(need("dflash.conv_kernel_size")),
            "conv_group_size": int(need("dflash.conv_group_size")),
            "selector_rank": int(need("dflash.selector_rank")),
            "selector_top_k": int(need("dflash.selector_top_k")),
            # llama.cpp stores the hidden state's index, one past the layer whose output it is
            "target_layer_ids": [int(v) - 1 for v in need("dflash.target_layers")],
            "mask_token_id": int(need("tokenizer.ggml.mask_token_id")),
        },
    }


@contextlib.contextmanager
def drafter_source(src: Path, folder: Path):
    """(the drafter's model.safetensors, its config dict, its width in tokens): a directory's as they are, a GGUF's
    tensors decoded into a temporary BF16 safetensors file."""
    if src.is_dir():
        weights, cfg_path = src / "model.safetensors", src / "config.json"
        if not weights.is_file() or not cfg_path.is_file():
            die(f"{src}: expected model.safetensors and config.json")
        cfg = json.loads(cfg_path.read_text())
        yield weights, cfg, int(cfg.get("vocab_size", 0))
        return
    if not src.is_file() or src.suffix != ".gguf":
        die(f"{src}: expected a drafter directory or a .gguf")
    from gguf_reader import GGUFFile
    g = GGUFFile(src)
    cfg = gguf_config(g.metadata)
    tensors = {name: t for t in g.tensors if (name := hf_name(t.name)) is not None}
    if unknown := [t.name for t in g.tensors if hf_name(t.name) is None]:
        die(f"{src}: tensors the engine has no place for: {', '.join(unknown[:6])}")
    if "candidate_selector.successor_codebook" not in tensors:
        die(f"{src}: no selector codebooks (not a DFlash 2 drafter)")
    head, at = {}, 0
    for name, t in tensors.items():
        shape = [int(d) for d in reversed(t.shape)]   # GGUF lists the fastest dimension first
        head[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [at, at + 2 * math.prod(shape)]}
        at += 2 * math.prod(shape)
    data = np.memmap(src, dtype=np.uint8, mode="r")
    text = json.dumps(head).encode("utf-8")
    with staged_file(folder, ".drafter-gguf-") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for name, t in tensors.items():
            n = t.elements
            size = t.expected_bytes()
            if size is None:
                die(f"{src}: {t.name}: unknown type {t.type_name}")
            off = g.data_start + t.offset
            f.write(to_bf16(decode(t.type_name, np.asarray(data[off:off + size]), n)))
        f.close()
        vocab = head["candidate_selector.successor_codebook"]["shape"][0]
        yield Path(f.name), cfg, vocab


def build(a, job_class, source_record) -> None:
    from convert_splice import ModelFile
    pack, out = Path(a.for_pack), Path(a.out)
    if not pack.is_file():
        die(f"missing input: {pack}")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if not out.parent.is_dir():
        die(f"{out.parent} does not exist")
    target = json.loads(ModelFile(str(pack), one_file=True).read("meta"))
    kv = target.get("gguf_kv") or {}
    arch = kv.get("general.architecture")
    if arch != "qwen4exp":
        die(f"{pack} is no qwen4exp pack")
    tokens = kv.get("tokenizer.ggml.tokens")
    vocab = len(tokens) if isinstance(tokens, list) else int(kv.get("qwen4exp.vocab_size", 0))
    hidden, layers = int(kv["qwen4exp.embedding_length"]), int(kv["qwen4exp.block_count"])
    meta = {
        "format": "basalt", "version": 2, "name": a.name or out.stem, "converter": {"tool": "tools/convert/convert.py"},
        "sources": [], "drafter_for": target.get("name"), "tensors": {},
        # what the engine checks the pack it runs beside against
        "gguf_kv": {"general.architecture": arch, "qwen4exp.embedding_length": hidden, "qwen4exp.block_count": layers,
                    "qwen4exp.vocab_size": vocab},
    }
    partial, w = S.stage_pack(out)
    job = job_class(w)
    ok = False
    try:
        print("writing sections:", flush=True)
        if a.drafter:
            src = Path(a.drafter)
            with drafter_source(src, out.parent) as (weights, cfg, drafter_vocab):
                if drafter_vocab != vocab:
                    die(f"the drafter's vocabulary is {drafter_vocab} tokens, the target's {vocab}")
                rec = dflash2_record(weights, {**cfg, "vocab_size": drafter_vocab}, hidden, vocab, layers)
                meta["sources"].append(source_record(src if src.is_file() else src / "model.safetensors"))
                with staged_file(out.parent, ".dflash2-") as tmp:
                    write_section(weights, rec["tensors"], tmp, not a.drafter_q8)
                    rec["bytes"] = tmp.tell()
                    tmp.close()
                    job.file(SECTION, tmp.name)
                meta["dflash2"] = rec
        else:
            mtp = S.Mtp(a.mtp_source, a.mtp_dense)
            job.chunks("mtp/dense", mtp.dense_chunks())
            job.bytes("mtp/dense.index", mtp.dense_index())
            with multiprocessing.Pool(max(1, min(a.workers, S.MTP_NE))) as pool:
                job.chunks("mtp/experts", mtp.expert_chunks(pool), mtp.expert_bytes)
            if a.draft_vocab:
                job.bytes("mtp/draft_vocab", S.draft_vocab_bytes(a.draft_vocab, vocab))
            meta["mtp"] = {"source_sha256": mtp.source_sha256(), "expert_format": "q2_0",
                           "draft_vocab": bool(a.draft_vocab),
                           "dense": {"tuning": "self_distilled", "sha256": mtp.tuned_sha256} if mtp.tuned else {"tuning": None}}
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            w.f.close()
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {out} is {out.stat().st_size} bytes")
