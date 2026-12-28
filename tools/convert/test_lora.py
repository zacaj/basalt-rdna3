"""The LoRA converter on a tiny base: names, shapes and, above all, the GDN value-head order.

The expected order is written out here from llama.cpp's rule (the converter's own `gdn_index` is not used): the
checkpoint groups the V heads by K head, [k, r, width], and the GGUF lists them as [r, k, width].

    python3 -m unittest discover -s tools/convert -p 'test_lora.py'
"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lora  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402

K_HEADS, V_HEADS, WIDTH, HIDDEN, RANK = 2, 6, 8, 32, 4
QK, ZV = 2 * K_HEADS * WIDTH, V_HEADS * WIDTH

# module -> (n_in, n_out) of the matrix it adapts
MODULES = {
    "linear_attn.in_proj_qkv": (HIDDEN, QK + ZV),
    "linear_attn.in_proj_z": (HIDDEN, ZV),
    "linear_attn.out_proj": (ZV, HIDDEN),
    "self_attn.q_proj": (HIDDEN, 16),
    "self_attn.k_proj": (HIDDEN, 16),
    "self_attn.v_proj": (HIDDEN, 16),
    "self_attn.o_proj": (16, HIDDEN),
    "mlp.shared_expert.gate_proj": (HIDDEN, 16),
    "mlp.shared_expert.up_proj": (HIDDEN, 16),
    "mlp.shared_expert.down_proj": (16, HIDDEN),
}


def v_order(x: np.ndarray, axis: int) -> np.ndarray:
    """The V positions of `x` along `axis`, checkpoint order -> GGUF order."""
    x = np.moveaxis(x, axis, 0)
    y = x.reshape(K_HEADS, V_HEADS // K_HEADS, WIDTH, *x.shape[1:]).swapaxes(0, 1).reshape(x.shape)
    return np.moveaxis(y, 0, axis)


def write_base(path: Path) -> None:
    w = GGUFWriter()
    w.add("general.architecture", "qwen4exp")
    w.add("qwen4exp.ssm.group_count", K_HEADS, "u32")
    w.add("qwen4exp.ssm.time_step_rank", V_HEADS, "u32")
    w.add("qwen4exp.ssm.state_size", WIDTH, "u32")

    def add(name, n_in, n_out):
        w.add_raw(f"blk.0.{name}.weight", [n_in, n_out], "BF16", bytes(2 * n_in * n_out))

    add("attn_qkv_gate", HIDDEN, QK + ZV + ZV)   # llama.cpp writes qkv and the gate as one weight
    for module, (n_in, n_out) in MODULES.items():
        if lora.TARGETS[module] not in ("attn_qkv", "attn_gate"):
            add(lora.TARGETS[module], n_in, n_out)
    w.write(path)


def adapter_tensors(seed: int = 1) -> dict[str, np.ndarray]:
    """Random BF16 bit patterns (finite ones), so a reordered or rounded value cannot go unseen."""
    rng = np.random.default_rng(seed)
    out = {}
    for module, (n_in, n_out) in MODULES.items():
        for side, shape in (("A", (RANK, n_in)), ("B", (n_out, RANK))):
            out[f"model.layers.0.{module}.lora_{side}"] = rng.integers(0x3000, 0x4000, shape, dtype="<u2")
    return out


def write_adapter(path: Path, tensors: dict, dtype: str = "BF16", **meta) -> None:
    head = {"__metadata__": {"format": "pilot_lora_v1", "alpha": "8", "rank": str(RANK), **meta}}
    at = 0
    for name, a in tensors.items():
        head[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [at, at + a.nbytes]}
        at += a.nbytes
    text = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(a.tobytes() for a in tensors.values()))


class LoraConvert(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.base, self.adapter, self.out = (self.dir / n for n in ("base.gguf", "a.safetensors", "out.gguf"))
        write_base(self.base)

    def read_out(self) -> tuple[dict, dict[str, np.ndarray]]:
        g = GGUFFile(self.out)
        raw = self.out.read_bytes()
        tensors = {}
        for t in g.tensors:
            self.assertEqual(t.type_name, "BF16")
            at = g.data_start + t.offset
            tensors[t.name] = np.frombuffer(raw[at:at + t.expected_bytes()], "<u2").reshape(t.shape[::-1])
        return g.metadata, tensors

    def test_names_metadata_and_value_head_order(self):
        src = adapter_tensors()
        write_adapter(self.adapter, src)
        self.assertEqual(lora.convert(self.adapter, self.base, self.out), len(MODULES))
        meta, got = self.read_out()
        self.assertEqual((meta["general.type"], meta["general.architecture"], meta["adapter.type"]),
                         ("adapter", "qwen4exp", "lora"))
        self.assertEqual(meta["adapter.lora.alpha"], 8.0)
        self.assertEqual(sorted(got), sorted(f"blk.0.{lora.TARGETS[m]}.weight.lora_{s}" for m in MODULES for s in "ab"))
        for module in MODULES:
            a, b = (src[f"model.layers.0.{module}.lora_{s}"] for s in "AB")
            if module == "linear_attn.in_proj_qkv":
                b = np.concatenate([b[:QK], v_order(b[QK:], 0)])
            elif module == "linear_attn.in_proj_z":
                b = v_order(b, 0)
            elif module == "linear_attn.out_proj":
                a = v_order(a, 1)
            name = f"blk.0.{lora.TARGETS[module]}.weight"
            np.testing.assert_array_equal(got[name + ".lora_a"], a, err_msg=module)
            np.testing.assert_array_equal(got[name + ".lora_b"], b, err_msg=module)

    def test_value_head_order_is_not_the_identity(self):
        x = np.arange(ZV)
        self.assertFalse(np.array_equal(v_order(x, 0), x))

    def refused(self, tensors: dict, message: str, dtype: str = "BF16", **meta):
        write_adapter(self.adapter, tensors, dtype, **meta)
        with self.assertRaisesRegex(S.ConvertError, message):
            lora.convert(self.adapter, self.base, self.out)
        self.assertFalse(self.out.exists())

    def test_refusals(self):
        src = adapter_tensors()
        key = "model.layers.0.self_attn.q_proj.lora_"
        self.refused({**src, "model.layers.0.mlp.experts.gate_proj.lora_A": src[key + "A"]}, "not a tensor")
        self.refused({k: v for k, v in src.items() if k != key + "B"}, "is missing")
        self.refused({**src, key + "B": src[key + "B"][:-1]}, "do not fit")
        self.refused({**src, key + "A": src[key + "A"][:-1]}, "do not fit")
        self.refused({k.replace("layers.0.", "layers.1."): v for k, v in src.items()}, "the base has no")
        self.refused(src, "BF16", dtype="F16")
        self.refused(src, "only pilot_lora_v1", format="peft")
        self.refused(src, "do not fit", rank="8")


if __name__ == "__main__":
    unittest.main()
