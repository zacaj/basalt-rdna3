"""Per-architecture conversion rules for tools/convert/convert.py, keyed by the GGUF's `general.architecture`.

An architecture says how its source tensors are stored in the pack (the float form the engine reads, tensors that get
a section of their own), which optional sections it carries, and the license, sampling defaults and extra `meta` keys.
Everything else (tokenizer, dense/gguf, experts, container) is shared.
"""
from __future__ import annotations

import re
from pathlib import Path


def gguf_stem(path) -> str:
    """The file name alone, with a trailing `.gguf` (any case) and a shard suffix `-<digits>-of-<digits>` (any case) stripped."""
    name = re.sub(r"\.gguf$", "", Path(path).name, flags=re.IGNORECASE)
    return re.sub(r"-\d+-of-\d+$", "", name, flags=re.IGNORECASE)


class Arch:
    name = ""
    # float form the engine reads each dense tensor in (name without `blk.N.`); empty = tensors are stored as they are
    form_table: dict[str, str] = {}
    # tensors kept out of the dense pool (they are served from `gguf` or from a section of their own)
    not_in_dense: frozenset = frozenset()
    # tensor name -> section that holds it alone (2 MiB aligned); such tensors are left out of `gguf`
    own_sections: dict[str, str] = {}

    def own_section_bytes(self, name, tensor):
        """Bytes of a tensor that gets a section of its own (default: the GGUF block geometry)."""
        return tensor.expected_bytes()

    # the engine reads every tensor from `gguf`: a converted one replaces the source's bytes there, no dense pool
    forms_in_gguf = False
    # drafter, hc8 and vision sections
    side_sections = True
    # only the vision projector section (vision/mmproj), written when --mmproj is given
    mmproj_only = False
    projector_type = ""
    # needs the model's Hugging Face directory (--hf-dir) for its license text and config.json
    needs_hf_dir = False
    # takes a DSpark drafter GGUF (--dspark) as the dspark/gguf section
    dspark_ok = False
    # the model's sampling defaults, for a GGUF that does not carry them (llama.cpp's general.sampling.* keys)
    sampling_kv: dict = {}

    def form_of(self, name: str):
        return self.form_table.get(re.sub(r"^blk\.\d+\.", "", name))

    def native(self, name: str, type_name: str) -> bool:
        """A quantized tensor the engine reads from the source bytes as they are."""
        return self.form_of(name) is None

    def split_source(self, model, kv: dict) -> None:
        """Rewrites the source model's tensor table before anything reads it (a weight a converter stored merged is two tensors
        of the pack)."""

    def mtp_layers(self, kv: dict) -> list[int]:
        """Layers of the source that are the drafter's: written to mtp/* sections instead of the main ones."""
        return []

    def hf_meta(self, hf_dir) -> dict:
        """Meta keys read from the Hugging Face directory (--hf-dir): the license text and the config."""
        return {}

    def license(self, kv: dict) -> dict:
        raise NotImplementedError

    def default_name(self, first_gguf, kv: dict, sections_from: bool = False) -> str:
        raise NotImplementedError

    def meta_extra(self, kv: dict, tensors: dict, own: dict) -> dict:
        """Keys added to `meta`: `tensors` are the `gguf` tensors' entries, `own` the own-section tensors' ones."""
        return {}

    def check(self, kv: dict, own: dict) -> None:
        """Raise ConvertError when the source does not fit this architecture."""

    def check_tensors(self, tensors: dict) -> None:
        """Raise ConvertError when any source tensor's type or layout does not fit this architecture."""

    def finish_kv(self, kv: dict, tensors: list) -> None:
        """Rewrites `kv` in place before it is written as meta.gguf_kv: `tensors` are the source's (name, shard, offset, size,
        info) rows, for a value only the weights hold."""


def drop_nextn(model, kv, arch_name):
    """Some llama.cpp Qwen4 GGUFs (Unsloth's, bartowski's) store the next-n draft layer as the last `nextn_predict_layers`
    blocks (block_count 41 for Qwen4-35B-A3B, `blk.40.nextn.*` beside an ordinary block's tensors). The engine reads no
    drafter from a qwen4exp GGUF's blocks: kept, the layer would become one more main layer. So its tensors leave the source,
    and the metadata reads as the GGUF without them (llama.cpp's own split of the same model: block_count 40, no
    nextn_predict_layers, the per-layer arrays one entry shorter); the drafter comes from --sections-from or there is none.
    Returns the metadata as the rest of the conversion reads it."""
    k, n = int(kv.get(f"{arch_name}.nextn_predict_layers", 0) or 0), int(kv.get(f"{arch_name}.block_count", 0) or 0)
    from model_sections import ConvertError
    markers = {int(m[1]) for name in model.where if (m := re.match(r"blk\.(\d+)\.nextn\.", name))}
    for block in sorted(markers):
        if not n - k <= block < n:
            raise ConvertError(f"blk.{block} has next-n tensors outside the {k} declared draft blocks of {n}")
    if k <= 0:
        return kv
    if k >= n:
        raise ConvertError(f"{arch_name}.nextn_predict_layers {k} leaves no main layer of block_count {n}")
    drop = set(range(n - k, n))
    layer = lambda name: int(m.group(1)) if (m := re.match(r"blk\.(\d+)\.", name)) else None
    for L in sorted(drop):
        if L not in markers:
            raise ConvertError(f"blk.{L} is a next-n layer by qwen4exp.nextn_predict_layers but has no blk.{L}.nextn.* tensors")
    gone = [name for name in model.where if layer(name) in drop]
    for name in gone:
        del model.where[name]

    def trimmed(md):
        out = {}
        for key, v in md.items():
            if key == f"{arch_name}.nextn_predict_layers":
                continue
            if key == f"{arch_name}.block_count":
                v = n - k
            # PLE arrays index heads, n-gram positions or selected layers, never the block table.
            elif (key.startswith(arch_name + ".") and not key.startswith(arch_name + ".ple.")
                  and isinstance(v, list) and len(v) == n):
                v = v[:n - k]
            out[key] = v
        return out
    # the shards' own metadata, which the tensor table and the pack's gguf_kv are read from
    for g in getattr(model, "files", ()):
        new = trimmed(g.metadata)
        g.metadata.clear()
        g.metadata.update(new)
    print(f"note: blocks {', '.join(f'blk.{L}' for L in sorted(drop))} are the GGUF's next-n draft layer ({len(gone)} tensors): "
          f"left out; the pack has {n - k} layers and takes its drafter from --sections-from, if given", flush=True)
    return trimmed(kv)


REGISTRY: dict[str, Arch] = {}


def register(arch: Arch, *names: str) -> None:
    for n in names or (arch.name,):
        REGISTRY[n] = arch


def for_architecture(name) -> Arch:
    """The rules for `general.architecture`; an architecture without its own entry is converted as Flash-Next."""
    from . import qwen4exp, qwen35, deepseek41, hy4flash, glm5next, museglimmer  # noqa: F401  (register themselves)
    return REGISTRY.get(name) or REGISTRY["qwen4exp"]
