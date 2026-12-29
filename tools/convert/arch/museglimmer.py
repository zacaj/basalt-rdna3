"""Muse Glimmer 1.5 from its Q4_K GGUF (`general.architecture` `muse-glimmer`: Meta's INT4 quantization-aware weights stored
losslessly as Q4_K), the route that needs no NVFP4 tensor cores. The NVFP4 release has its own converter
(checkpoint_museglimmer.py); this one keeps the GGUF's tensors as they are (Q4_K projections, token embedding and head;
F32 norms with the release's `1 + w` already folded in) and writes the keys the engine's loader reads under the pack's
architecture name `museglimmer`:

  museglimmer.*                the GGUF's `muse-glimmer.*` keys, renamed
  attention.post_norm_epsilon  1e-8, the post-attention and post-FFN norms' epsilon (llama.cpp's constant)
  output_multiplier            the GGUF's logit_scale
  attention.q_scale            the factor every layer's q norm weight holds (the GGUF folds the query scale into it; the engine
                               norms q without a weight and multiplies by q_scale / sqrt(head_dim)); checked equal everywhere
The k norm weights must all be 1 (the engine norms k without a weight). No vision tower. `--dspark FILE` adds Meta's drafter GGUF (dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K-meta-models.gguf) whole as
section dspark/gguf; the engine reads its geometry and tensors from that GGUF (pack.cpp).
"""
from __future__ import annotations

import struct

from . import Arch, gguf_stem, register

SRC = "muse-glimmer."
DST = "museglimmer."
POST_NORM_EPS = 1e-8
PROJECTIONS = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
# the GGUF types a layer's projection or the head may have (the engine's matrix-vector and MMQ kernels cover them); the
# embedding is Q4_K or BF16
TYPES = ("Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K", "Q2_K", "Q2_0", "IQ4_XS", "IQ3_XXS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_S",
         "IQ1_M", "IQ1_S")
NORMS = ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "attn_q_norm", "attn_k_norm")


class MuseGlimmer(Arch):
    name = "muse-glimmer"
    side_sections = False
    dspark_ok = True          # `--dspark FILE`: Meta's DFlash 2 drafter GGUF (arch `dflash`), kept whole as section dspark/gguf
    sampling_kv = {}

    def license(self, kv):
        return {"name": "Apache-2.0"}

    def default_name(self, first_gguf, kv, sections_from=False):
        return kv.get("general.name") or gguf_stem(first_gguf)

    def check(self, kv, own):
        from model_sections import ConvertError
        n = int(kv[SRC + "block_count"])
        pat = kv.get(SRC + "attention.sliding_window_pattern")
        if not isinstance(pat, list) or len(pat) != n:
            raise ConvertError(f"attention.sliding_window_pattern lists {len(pat) if pat else 0} layers, the model has {n}")
        if int(kv[SRC + "attention.key_length"]) != 128 or int(kv[SRC + "attention.value_length"]) != 128:
            raise ConvertError("the engine runs heads of 128 only")

    def check_tensors(self, tensors):
        from model_sections import ConvertError
        for t in tensors.values():   # some GGUFs declare every tensor 4-D: the pack's shapes drop the trailing 1s
            while len(t.shape) > 1 and t.shape[-1] == 1:
                t.shape = t.shape[:-1]
        n = max(int(k.split(".")[1]) for k in tensors if k.startswith("blk.")) + 1
        for name, types in (("token_embd.weight", ("Q4_K", "BF16")), ("output.weight", TYPES)):
            if tensors.get(name) is None or tensors[name].type_name not in types:
                raise ConvertError(f"{name} is {'missing' if tensors.get(name) is None else tensors[name].type_name}, not one of "
                                   + ", ".join(types))
        if tensors.get("output_norm.weight") is None or tensors["output_norm.weight"].type_name != "F32":
            raise ConvertError("output_norm.weight is not F32")
        for l in range(n):
            for s in PROJECTIONS:
                t = tensors.get(f"blk.{l}.{s}.weight")
                if t is None or t.type_name not in TYPES:
                    raise ConvertError(f"blk.{l}.{s}.weight is {'missing' if t is None else t.type_name}, not one of "
                                       + ", ".join(TYPES))
            for s in NORMS:
                t = tensors.get(f"blk.{l}.{s}.weight")
                if t is None or t.type_name != "F32":
                    raise ConvertError(f"blk.{l}.{s}.weight is {'missing' if t is None else t.type_name}, not F32")

    def finish_kv(self, kv, tensors):
        from model_sections import ConvertError
        q_scale = None
        for name, src, off, size, t in tensors:
            if not (name.endswith(".attn_q_norm.weight") or name.endswith(".attn_k_norm.weight")):
                continue
            with open(src, "rb") as f:
                f.seek(off)
                vals = struct.unpack(f"<{size // 4}f", f.read(size))
            if name.endswith("attn_k_norm.weight"):
                if any(v != 1.0 for v in vals):
                    raise ConvertError(f"{name} is not all ones: the engine norms k without a weight")
            else:
                if len(set(vals)) != 1 or (q_scale is not None and vals[0] != q_scale):
                    raise ConvertError(f"{name} is not one constant equal to the other layers' (the query scale folded into the q norm)")
                q_scale = vals[0]
        if q_scale is None:
            raise ConvertError("no attn_q_norm.weight tensors")
        for k in [k for k in kv if k.startswith(SRC)]:
            kv[DST + k[len(SRC):]] = kv.pop(k)
        kv["general.architecture"] = "museglimmer"
        kv[DST + "attention.post_norm_epsilon"] = POST_NORM_EPS
        kv[DST + "attention.q_scale"] = q_scale
        kv[DST + "output_multiplier"] = kv[DST + "logit_scale"]
        kv["tokenizer.ggml.pre"] = "museglimmer"

    def meta_extra(self, kv, tensors, own):
        return {"arch": "museglimmer", "weights": "q4_k"}


register(MuseGlimmer(), "muse-glimmer")
