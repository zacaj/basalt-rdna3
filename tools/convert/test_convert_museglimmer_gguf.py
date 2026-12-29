"""Unit tests for tools/convert/arch/museglimmer.py (Muse Glimmer 1.5 Q4_K GGUF -> .basalt conversion)."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "convert"))

from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402

EMBED, VOCAB, HEADS, HEAD_DIM, FF, LAYERS = 256, 16, 2, 128, 512, 2
Q_SCALE = 0.25


def _write_gguf(path: pathlib.Path, *, k_norm: float = 1.0, q_norms: tuple[float, float] = (Q_SCALE, Q_SCALE),
                gate_type: str = "Q4_K", key_length: int = HEAD_DIM) -> None:
    """A tiny muse-glimmer GGUF: 2 layers, hidden 256, 2 query heads and 1 kv head of 128, all projections Q4_K."""
    rng = np.random.RandomState(7)
    gw = GGUFWriter()
    gw.add("general.architecture", "muse-glimmer")
    gw.add("general.type", "model")
    gw.add("general.name", "Muse-Glimmer-Tiny")
    gw.add("muse-glimmer.block_count", LAYERS, "u32")
    gw.add("muse-glimmer.context_length", 1024, "u32")
    gw.add("muse-glimmer.embedding_length", EMBED, "u32")
    gw.add("muse-glimmer.feed_forward_length", FF, "u32")
    gw.add("muse-glimmer.attention.head_count", HEADS, "u32")
    gw.add("muse-glimmer.attention.head_count_kv", 1, "u32")
    gw.add("muse-glimmer.attention.key_length", key_length, "u32")
    gw.add("muse-glimmer.attention.value_length", key_length, "u32")
    gw.add("muse-glimmer.attention.sliding_window", 64, "u32")
    gw.add("muse-glimmer.attention.sliding_window_pattern", [True, False], "array:bool")
    gw.add("muse-glimmer.logit_scale", 0.196, "f32")
    toks = [f"t{i}" for i in range(VOCAB)]
    gw.add("tokenizer.ggml.model", "gpt2")
    gw.add("tokenizer.ggml.tokens", toks, "array:string")
    gw.add("tokenizer.ggml.token_type", [1] * VOCAB, "array:i32")
    gw.add("tokenizer.ggml.merges", [], "array:string")
    gw.add("tokenizer.chat_template", "{{ messages }}")

    def q4(name: str, n_in: int, n_out: int, type_name: str = "Q4_K") -> None:
        block = {"IQ4_NL": 144, "Q4_K": 144, "Q5_K": 176, "Q8_0": 272}[type_name]
        data = rng.randint(0, 256, size=(n_in // 256 * n_out, block)).astype(np.uint8).tobytes()
        gw.add_raw(name, [n_in, n_out], type_name, data)

    qd, kd = HEADS * HEAD_DIM, HEAD_DIM
    q4("token_embd.weight", EMBED, VOCAB)
    q4("output.weight", EMBED, VOCAB)
    gw.add_f32("output_norm.weight", np.full(EMBED, 1.5, np.float32))
    for l in range(LAYERS):
        b = f"blk.{l}."
        q4(b + "attn_q.weight", EMBED, qd)
        q4(b + "attn_k.weight", EMBED, kd)
        q4(b + "attn_v.weight", EMBED, kd)
        q4(b + "attn_gate.weight", EMBED, qd)
        q4(b + "attn_output.weight", qd, EMBED)
        q4(b + "ffn_gate.weight", EMBED, FF, gate_type)
        q4(b + "ffn_up.weight", EMBED, FF)
        q4(b + "ffn_down.weight", FF, EMBED)
        for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            gw.add_f32(b + n + ".weight", np.full(EMBED, 1.25, np.float32))
        gw.add_f32(b + "attn_q_norm.weight", np.full(HEAD_DIM, q_norms[l], np.float32))
        gw.add_f32(b + "attn_k_norm.weight", np.full(HEAD_DIM, k_norm, np.float32))
    gw.write(path)


class MuseGlimmerGgufTest(unittest.TestCase):
    def _convert(self, td: pathlib.Path, **kw):
        src, out = td / "tiny.gguf", td / "tiny.basalt"
        _write_gguf(src, **kw)
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "convert" / "convert.py"), "--gguf", str(src),
                            "--out", str(out), "--no-vision", "--workers", "2", "--force"], capture_output=True, text=True)
        return r, out

    @needs_regex
    def test_q4k_gguf_converts(self):
        with tempfile.TemporaryDirectory() as d:
            r, out = self._convert(pathlib.Path(d))
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            m = ModelFile(str(out))
            meta = json.loads(m.read("meta"))
            self.assertEqual(meta["arch"], "museglimmer")
            self.assertEqual(meta["weights"], "q4_k")
            kv = meta["gguf_kv"]
            self.assertEqual(kv["general.architecture"], "museglimmer")
            self.assertEqual(kv["museglimmer.block_count"], LAYERS)
            self.assertEqual(kv["museglimmer.attention.q_scale"], Q_SCALE)
            self.assertAlmostEqual(kv["museglimmer.attention.post_norm_epsilon"], 1e-8)
            self.assertAlmostEqual(kv["museglimmer.output_multiplier"], 0.196, places=6)
            self.assertEqual(kv["tokenizer.ggml.pre"], "museglimmer")
            self.assertFalse([k for k in kv if k.startswith("muse-glimmer.")])

    @needs_regex
    def test_other_projection_types_convert(self):
        with tempfile.TemporaryDirectory() as d:
            r, out = self._convert(pathlib.Path(d), gate_type="Q5_K")
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            meta = json.loads(ModelFile(str(out)).read("meta"))
            self.assertEqual(meta["tensors"]["blk.0.ffn_gate.weight"]["type"], "Q5_K")

    @needs_regex
    def test_refusals(self):
        cases = (({"k_norm": 2.0}, "not all ones"),
                 ({"q_norms": (Q_SCALE, 0.5)}, "not one constant"),
                 ({"gate_type": "IQ4_NL"}, "ffn_gate.weight is IQ4_NL, not one of"),
                 ({"key_length": 64}, "heads of 128"))
        for kw, message in cases:
            with self.subTest(**kw), tempfile.TemporaryDirectory() as d:
                r, out = self._convert(pathlib.Path(d), **kw)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(message, r.stderr + r.stdout)
                self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
