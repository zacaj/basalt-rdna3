"""Qwen3.8-27B (dense `qwen35`) from a llama.cpp GGUF. The quantized projections and output head stay as the GGUF has
them (the engine runs each matrix in its own quant type); what the engine reads as BF16 (the token embedding and the GDN a
and b projections) is dequantized and rounded once, which needs --compat-bf16. The GGUF's next-n (MTP) block is left out; a
DFlash 2 block drafter comes from --drafter (checkpoint_qwen35.Drafter)."""
from __future__ import annotations

from . import Arch, drop_nextn, gguf_stem, register
from .qwen4exp import APACHE_TEXT


class Qwen35(Arch):
    name = "qwen35"
    form_table = {"token_embd.weight": "BF16", "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16"}
    side_sections = False
    forms_in_gguf = True

    def split_source(self, model, kv):
        drop_nextn(model, kv, "qwen35")

    def license(self, kv):
        return {"name": "Apache License 2.0", "text": APACHE_TEXT}

    def default_name(self, first_gguf, kv, sections_from=False):
        return kv.get("general.name") or gguf_stem(first_gguf)


register(Qwen35())
