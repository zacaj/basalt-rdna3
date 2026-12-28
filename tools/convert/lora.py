"""A `pilot_lora_v1` LoRA adapter (safetensors) -> the adapter GGUF the engine reads, in llama.cpp's LoRA layout.

    python tools/convert/lora.py ADAPTER.safetensors --base BASE.gguf -o ADAPTER.gguf

The base GGUF (its first shard, if split) gives the tensor names, the shapes and the GDN head counts; it is only read.
The adapter is in the checkpoint's order and the GGUF lists the GDN value heads in another, so the V rows of `attn_qkv`'s
B, the rows of `attn_gate`'s B and the columns of `ssm_out`'s A are reordered.  The BF16 values are copied, not rounded,
and `alpha` is stored rather than folded into B.  qwen4exp only."""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import model_sections as S  # noqa: E402
from arch import for_architecture  # noqa: E402
from dfly_attach import read_header  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402

ARCH = "qwen4exp"
FORMAT = "pilot_lora_v1"
TARGETS = {
    "linear_attn.in_proj_qkv": "attn_qkv",
    "linear_attn.in_proj_z": "attn_gate",
    "linear_attn.out_proj": "ssm_out",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
}
NAME = re.compile(r"model\.layers\.(\d+)\.(.+)\.lora_([AB])")


def read_base(path: pathlib.Path) -> tuple[dict[str, list[int]], int, int, int]:
    """The base's tensors by the pack's names (name -> [n_in, n_out]), and its K heads, V heads and head width."""
    model = S.SourceModel(S.expand_shards(path))
    kv = {k: v for g in model.files for k, v in g.metadata.items()}
    if kv.get("general.architecture") != ARCH:
        raise S.ConvertError(f"{path.name}: the base is {kv.get('general.architecture')!r}, not {ARCH}")
    for_architecture(ARCH).split_source(model, kv)   # attn_qkv_gate -> attn_qkv and attn_gate, as in the pack
    heads = [kv.get(f"{ARCH}.ssm.{key}") for key in ("group_count", "time_step_rank", "state_size")]
    if not all(heads) or heads[1] % heads[0]:
        raise S.ConvertError(f"{path.name}: unusable GDN head counts (K heads, V heads, width: {heads})")
    return {name: list(t.shape) for name, (_, t, _) in model.where.items()}, *map(int, heads)


def read_adapter(path: pathlib.Path) -> tuple[dict[tuple[int, str], dict[str, np.ndarray]], float, int]:
    """(layer, module) -> {"A": [rank, n_in], "B": [n_out, rank]} as BF16 bit patterns, with alpha and rank."""
    head, start = read_header(path)
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        meta = json.loads(f.read(n)).get("__metadata__") or {}
    if meta.get("format") != FORMAT:
        raise S.ConvertError(f"{path.name}: format {meta.get('format')!r}, only {FORMAT} is read")
    try:
        alpha, rank = float(meta["alpha"]), int(meta["rank"])
    except (KeyError, ValueError):
        raise S.ConvertError(f"{path.name}: the metadata lacks a numeric alpha and rank") from None
    if rank <= 0 or not alpha > 0:
        raise S.ConvertError(f"{path.name}: alpha {alpha} and rank {rank} must be positive")
    pairs: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    with path.open("rb") as f:
        for key, info in head.items():
            m = NAME.fullmatch(key)
            if m is None or m[2] not in TARGETS:
                raise S.ConvertError(f"{path.name}: {key} is not a tensor this converter maps")
            shape, (lo, hi) = info.get("shape"), info["data_offsets"]
            if info.get("dtype") != "BF16" or len(shape) != 2 or hi - lo != 2 * shape[0] * shape[1]:
                raise S.ConvertError(f"{path.name}: {key} is not a BF16 matrix of its stored size")
            f.seek(start + lo)
            raw = f.read(hi - lo)
            if len(raw) != hi - lo:
                raise S.ConvertError(f"{path.name}: {key} is truncated")
            pairs.setdefault((int(m[1]), m[2]), {})[m[3]] = np.frombuffer(raw, "<u2").reshape(shape)
    if not pairs:
        raise S.ConvertError(f"{path.name}: no tensors")
    return pairs, alpha, rank


def convert(adapter: pathlib.Path, base: pathlib.Path, out: pathlib.Path) -> int:
    """Write `out`; returns the number of adapted matrices.  Nothing is written unless every tensor fits the base."""
    shapes, k_heads, v_heads, width = read_base(base)
    pairs, alpha, rank = read_adapter(adapter)
    w = GGUFWriter()
    w.add("general.type", "adapter")
    w.add("general.architecture", ARCH)
    w.add("adapter.type", "lora")
    w.add("adapter.lora.alpha", alpha, "f32")
    for (layer, module), pair in sorted(pairs.items()):
        where = f"{adapter.name}: layer {layer} {module}"
        name = f"blk.{layer}.{TARGETS[module]}.weight"
        if set(pair) != {"A", "B"}:
            raise S.ConvertError(f"{where}: lora_A or lora_B is missing")
        if name not in shapes:
            raise S.ConvertError(f"{where}: the base has no {name}")
        a, b = pair["A"], pair["B"]
        n_in, n_out = shapes[name]
        if a.shape != (rank, n_in) or b.shape != (n_out, rank):
            raise S.ConvertError(f"{where}: A {list(a.shape)} and B {list(b.shape)} do not fit {name} "
                                 f"[{n_in} -> {n_out}] at rank {rank}")
        # the GGUF's value-head order: `gdn_index[i]` is the checkpoint's index of the GGUF's position i
        if TARGETS[module] == "attn_qkv":
            b = b[S.gdn_index(n_out, 2 * k_heads * width, v_heads, k_heads, width)]
        elif TARGETS[module] == "attn_gate":
            b = b[S.gdn_index(n_out, 0, v_heads, k_heads, width)]
        elif TARGETS[module] == "ssm_out":
            a = a[:, S.gdn_index(n_in, 0, v_heads, k_heads, width)]
        w.add_raw(name + ".lora_a", [n_in, rank], "BF16", a.tobytes())
        w.add_raw(name + ".lora_b", [rank, n_out], "BF16", b.tobytes())
    w.write(out)
    return len(pairs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapter", type=pathlib.Path, help="the adapter's safetensors file")
    ap.add_argument("--base", type=pathlib.Path, required=True, help="the base model's GGUF (first shard)")
    ap.add_argument("-o", "--out", type=pathlib.Path, required=True, help="the adapter GGUF to write")
    ap.add_argument("--force", action="store_true", help="replace an existing output")
    args = ap.parse_args(argv)
    if args.out.exists() and not args.force:
        raise SystemExit(f"convert: {args.out} exists (--force replaces it)")
    try:
        n = convert(args.adapter, args.base, args.out)
    except (S.ConvertError, OSError) as e:
        raise SystemExit(f"convert: {e}") from None
    print(f"{n} adapted matrices -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
