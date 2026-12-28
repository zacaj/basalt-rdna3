"""Add Muse Glimmer's vision tower to a GGUF-route museglimmer pack from llama.cpp's mmproj GGUF.

    python3 tools/convert/museglimmer_vision_graft.py --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \\
        --config Muse-Glimmer-1.5-30B-NVFP4/ --into PACK.basalt --undo-dir DIR
    python3 tools/convert/museglimmer_vision_graft.py --roll-back --into PACK.basalt --undo-dir DIR

--config is a folder with the release's config.json and processor_config.json (its weights are not read).  The tensors
are appended as a `vision/weights` section and named as checkpoint_museglimmer_vision.py names the release's:

  norms, biases, patch and position tables, adapter and projection   BF16 (the GGUF's F32 and BF16)
  v.blk.L.attn_qkv      the GGUF's Q4_1 q and k and Q8_0 v, dequantized and rounded to MXFP8, rows q, k, v
  v.blk.L.attn_out, v.blk.L.ffn_down                                MXFP8 from Q4_1 / Q8_0
  v.blk.L.ffn_up        BF16 (the release stores NVFP4; the GGUF's Q4_1 would take a second lossy rounding)

llama.cpp's converter reorders the q and k rows of each head for its rotary layout; they are put back in the release's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_museglimmer_vision as V  # noqa: E402
import ggufq  # noqa: E402
from convert import source_record  # noqa: E402
from fp8_fp4_codecs import mxfp8_scaled  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from inkling2_gguf import _f32_to_bf16  # noqa: E402
from model_file import ModelFile, append_section, undo_append  # noqa: E402

SECTION = "vision/weights"
ALIGN = 4096
TYPE_ID = {"BF16": 30, "MXFP8": 46}
HEAD = 96


def die(msg: str) -> None:
    raise SystemExit("convert: " + msg)


class Release:
    """What checkpoint_museglimmer_vision reads of a release, without its weights."""

    def __init__(self, folder: Path):
        self.dir = folder
        cfg = folder / "config.json"
        if not cfg.is_file() or not (folder / "processor_config.json").is_file():
            die(f"{folder}: needs config.json and processor_config.json")
        self.config = json.loads(cfg.read_text(encoding="utf-8"))
        self.text = self.config["text_config"]


def checkpoint_rows(x: np.ndarray) -> np.ndarray:
    """q or k rows (or biases) back from llama.cpp's interleaved rope layout to the release's two halves."""
    n, half = x.shape[0], HEAD // 2
    j = np.arange(n) % HEAD
    return x[np.arange(n) - j + np.where(j < half, 2 * j, 2 * (j - half) + 1)]


def tensors(g: GGUFFile, vg):
    """(pack name, pack type, GGUF-order shape, bytes) of the whole tower."""
    have = {t.name: t for t in g.tensors}

    def f32(name: str) -> np.ndarray:
        t = have.get(name)
        if t is None:
            die(f"the mmproj lacks {name}")
        shape = [int(d) for d in reversed(t.shape)]
        raw = np.fromfile(g.path, dtype=np.uint8, count=t.expected_bytes(), offset=g.data_start + t.offset)
        if t.type_name == "F32":
            x = raw.view("<f4")
        elif t.type_name == "BF16":
            x = (raw.view("<u2").astype("<u4") << 16).view("<f4")
        else:
            x = ggufq.dequantize(raw.reshape(-1, t.expected_bytes() // int(np.prod(shape[:-1]))),
                                 ggufq.GGMLQuantizationType[t.type_name])
        return np.ascontiguousarray(x, dtype=np.float32).reshape(shape)

    def bf16(name: str, x: np.ndarray, shape: list[int]):
        if list(x.shape) != shape:
            die(f"{name}: {list(x.shape)} in the mmproj, the tower has {shape}")
        return name, "BF16", list(reversed(shape)), _f32_to_bf16(x).astype("<u2").tobytes()

    def mx8(name: str, x: np.ndarray, rows: int, K: int):
        if x.shape != (rows, K):
            die(f"{name}: {list(x.shape)} in the mmproj, the tower has [{rows}, {K}]")
        return name, "MXFP8", [K, rows], mxfp8_scaled(x, None)

    W, F, P, E = vg.w, vg.ff, vg.proj_hidden, vg.text_w
    frames = np.stack([f32("v.patch_embd.weight"), f32("v.patch_embd.weight.1")], axis=1)   # [W][frame][3][14][14]
    yield bf16("v.patch_embd", frames.reshape(W, -1), [W, vg.temporal * 3 * vg.patch ** 2])
    yield bf16("v.position_embd", f32("v.position_embd.weight"), [vg.pos_h * vg.pos_w, W])
    for name, src in (("v.ln_pre", "v.pre_ln"), ("v.ln_post", "v.post_ln")):
        for leaf in ("weight", "bias"):
            yield bf16(f"{name}.{leaf}", f32(f"{src}.{leaf}"), [W])
    yield bf16("v.adapter_fc1", f32("mm.0.weight"), [P, vg.out_hidden])
    yield bf16("v.adapter_fc2", f32("mm.1.weight"), [P, P])
    yield bf16("v.projection", f32("mm.2.weight"), [E, P])
    for l in range(vg.layers):
        b = f"v.blk.{l}."
        for leaf in ("ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"):
            yield bf16(b + leaf, f32(b + leaf), [W])
        for leaf in ("attn_out.bias", "ffn_down.bias"):
            yield bf16(b + leaf, f32(b + leaf), [W])
        yield bf16(b + "ffn_up.bias", f32(b + "ffn_up.bias"), [F])
        qkv = [f32(b + f"attn_{n}.weight") for n in "qkv"]
        bias = [f32(b + f"attn_{n}.bias") for n in "qkv"]
        qkv[:2] = [checkpoint_rows(x) for x in qkv[:2]]
        bias[:2] = [checkpoint_rows(x) for x in bias[:2]]
        yield mx8(b + "attn_qkv.weight", np.concatenate(qkv), 3 * W, W)
        yield bf16(b + "attn_qkv.bias", np.concatenate(bias), [3 * W])
        yield mx8(b + "attn_out.weight", f32(b + "attn_out.weight"), W, W)
        yield bf16(b + "ffn_up.weight", f32(b + "ffn_up.weight"), [F, W])
        yield mx8(b + "ffn_down.weight", f32(b + "ffn_down.weight"), W, F)


def graft(mmproj: Path, config: Path, pack: Path, undo_dir: Path) -> None:
    if not mmproj.is_file():
        die(f"missing input: {mmproj}")
    if undo_dir.exists():
        die(f"undo directory exists: {undo_dir}")
    release = Release(config)
    vg = V.VisionGeometry(release)
    g = GGUFFile(mmproj)
    g.path = mmproj
    if not str(g.metadata.get("clip.vision.projector_type", "")).startswith("muse-glimmer"):
        die(f"{mmproj}: not a Muse Glimmer mmproj")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != "museglimmer" or meta.get("weights") != "q4_k":
        die(f"{pack}: not a GGUF-route museglimmer pack")
    if SECTION in m.sections:
        die(f"{pack}: already carries a vision tower")

    entries: dict[str, dict] = {}
    digests: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="basalt_vision_graft_", dir=str(pack.parent)) as tmp:
        section = Path(tmp) / "vision.section"
        with section.open("wb") as out:
            for name, type_name, shape, data in tensors(g, vg):
                pos = out.tell()
                out.write(b"\0" * ((-pos) % ALIGN))
                off = out.tell()
                out.write(data)
                key = name
                entries[key] = {"type": type_name, "type_id": TYPE_ID[type_name], "shape": shape, "bytes": len(data),
                                "offset": off, "section": SECTION}
                digests[key] = hashlib.sha256(data).hexdigest()
        meta["tensors"].update(entries)
        kv = meta["gguf_kv"]
        kv.update(V.kv(release))
        kv["museglimmer.image_token_id"] = int(release.config["image_token_id"])
        kv["museglimmer.vision.mlp_up_bf16"] = True
        meta["vision"] = {"source": mmproj.name, "section": SECTION,
                          "form": "BF16; the block matrices MXFP8 from the mmproj's Q4_1 and Q8_0, the MLP's first BF16"}
        meta.setdefault("sources", []).append(source_record(mmproj))
        new_meta = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        try:
            append_section(str(pack), SECTION, str(section), new_meta, str(undo_dir))
        except (ValueError, OSError, FileExistsError) as e:
            die(str(e))

    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new section does not read back as written; --roll-back puts the file back")
    print(f"done: {pack} carries {len(entries)} vision tensors in {SECTION}, {pack.stat().st_size / (1 << 30):.2f} GiB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmproj", metavar="FILE", help="llama.cpp's Muse Glimmer mmproj GGUF")
    ap.add_argument("--config", metavar="DIR", help="the release's config.json and processor_config.json")
    ap.add_argument("--into", metavar="PACK.basalt", required=True)
    ap.add_argument("--undo-dir", metavar="DIR", required=True, help="a new directory for what --roll-back restores")
    ap.add_argument("--roll-back", action="store_true", help="restore the pack as it was before --into")
    a = ap.parse_args()
    if a.roll_back:
        if a.mmproj or a.config:
            ap.error("--roll-back takes only --into and --undo-dir")
        undo_append(a.into, a.undo_dir)
        print(f"done: {a.into} is as it was")
        return
    if not a.mmproj or not a.config:
        ap.error("--mmproj and --config are required without --roll-back")
    graft(Path(a.mmproj), Path(a.config), Path(a.into), Path(a.undo_dir))


if __name__ == "__main__":
    main()
