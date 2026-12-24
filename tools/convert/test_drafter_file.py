"""The drafter-only file's GGUF reading: the block decoders, llama.cpp's tensor names and the config from its metadata."""
import argparse
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dflash2_attach as D  # noqa: E402
import drafter_file as F  # noqa: E402
import model_sections as S  # noqa: E402
from convert_job import Job  # noqa: E402
from convert_splice import ModelFile  # noqa: E402
from model_file import ModelWriter  # noqa: E402


class Decode(unittest.TestCase):
    def test_q4_0(self):
        # one block: scale 0.5; values 0..15 are the low nibbles of bytes 0..15, values 16..31 the high ones
        low, high = np.arange(16, dtype=np.uint8), np.arange(16, dtype=np.uint8)[::-1]
        raw = np.frombuffer(np.float16(0.5).tobytes() + (low | high << 4).tobytes(), np.uint8)
        want = np.concatenate([np.arange(16) - 8, np.arange(16)[::-1] - 8]) * 0.5
        np.testing.assert_array_equal(F.decode("Q4_0", raw, 32), want)

    def test_q8_0(self):
        x = np.linspace(-1, 1, 64, dtype=np.float32)
        got = F.decode("Q8_0", np.frombuffer(S.q8_0(x), np.uint8), 64)
        np.testing.assert_allclose(got, x, atol=1 / 127)

    def test_bf16_round_trip_and_ties(self):
        x = np.array([1.0, -0.375, 3.0e-3], np.float32)
        u = np.frombuffer(F.to_bf16(x), np.uint16)
        np.testing.assert_allclose(S._bf16_to_f32(u.copy()), x, rtol=2 ** -8)
        half = np.array([1 + 2 ** -8, 1 + 3 * 2 ** -8], np.float32)   # halfway: to the even code
        self.assertEqual(list(np.frombuffer(F.to_bf16(half), np.uint16)), [0x3F80, 0x3F82])


class Gguf(unittest.TestCase):
    def test_names_cover_what_the_engine_reads(self):
        names = [F.hf_name(n) for n in F.GGUF_TOP] + [F.hf_name(f"blk.{i}.{n}") for i in range(2) for n in F.GGUF_LAYER]
        self.assertEqual(set(names), D.wanted(2))
        self.assertIsNone(F.hf_name("blk.0.unknown.weight"))

    def test_config(self):
        kv = {"general.architecture": "dflash", "dflash.block_count": 2, "dflash.embedding_length": 64,
              "dflash.feed_forward_length": 128, "dflash.attention.head_count": 4, "dflash.attention.head_count_kv": 2,
              "dflash.attention.key_length": 128, "dflash.rope.freq_base": 10000.0,
              "dflash.attention.layer_norm_rms_epsilon": 1e-6, "dflash.attention.sliding_window": 2048,
              "dflash.block_size": 8, "dflash.conv_kernel_size": 2, "dflash.conv_group_size": 16,
              "dflash.selector_rank": 256, "dflash.selector_top_k": 16, "dflash.target_layers": [6, 16],
              "tokenizer.ggml.mask_token_id": 7}
        cfg = F.gguf_config(kv)
        self.assertEqual(cfg["dflash_config"]["target_layer_ids"], [5, 15])   # llama.cpp stores them one higher
        self.assertEqual(cfg["dflash_config"]["mask_token_id"], 7)
        self.assertEqual(cfg["layer_types"], ["sliding_attention"] * 2)
        with self.assertRaises(SystemExit):
            F.gguf_config({"general.architecture": "qwen4exp"})


class MtpFile(unittest.TestCase):
    def test_from_a_fetched_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = []
            shapes = {S.MTP_EXPERTS[0]: [2, 128, 64], S.MTP_EXPERTS[1]: [2, 64, 64],
                      "mtp.layers.0.hyper_connection_mixer.input_mix_weight_up.weight": [64, 32],
                      "mtp.layers.0.input_layernorm.weight": [64]}
            for i, (name, shape) in enumerate(shapes.items()):
                data = np.full(int(np.prod(shape)), 0x3C00, np.uint16).tobytes()
                (tmp / f"{i}.bin").write_bytes(data)
                manifest.append({"name": name, "shape": shape, "file": f"{i}.bin", "sha256": hashlib.sha256(data).hexdigest()})
            (tmp / "mtp-manifest.json").write_text(json.dumps(manifest))
            meta = {"name": "tiny", "gguf_kv": {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 64,
                                               "qwen4exp.block_count": 2, "tokenizer.ggml.tokens": ["a", "b"]}}
            w = ModelWriter(str(tmp / "pack.basalt"))
            w.add_bytes("meta", json.dumps(meta).encode())
            w.close()
            a = argparse.Namespace(for_pack=str(tmp / "pack.basalt"), out=str(tmp / "drafter.basalt"), force=False,
                                   drafter=None, mtp_source=str(tmp), mtp_dense=None, draft_vocab=None, name=None, workers=1)
            with contextlib.redirect_stdout(io.StringIO()):
                F.build(a, Job, lambda p: {"path": Path(p).name})
            m = ModelFile(a.out, one_file=True)
            self.assertEqual(set(m.names()), {"mtp/dense", "mtp/dense.index", "mtp/experts", "meta"})
            self.assertEqual(len(m.read("mtp/experts")), 2 * 3 * (64 * 64 * 18 // 64))
            got = json.loads(m.read("meta"))
            self.assertEqual(got["gguf_kv"]["qwen4exp.vocab_size"], 2)
            self.assertEqual(got["mtp"]["expert_format"], "q2_0")
            self.assertIn("hyper_connection_mixer.input_mix_weight_up.weight bf16 64 32", m.read("mtp/dense.index").decode())


if __name__ == "__main__":
    unittest.main()
