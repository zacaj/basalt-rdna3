"""Tests for SourceModel tensor reads on a tiny synthetic split model.

    python3 -m unittest discover -s tools/convert -p 'test_model_sections.py'"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_sections as S  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402


class SourceModelReadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        rng = np.random.default_rng(11)
        self.a = rng.standard_normal((8, 16)).astype(np.float32)
        self.b = rng.integers(0, 256, 512, dtype=np.uint8)     # [32, 4] F32: 512 stored bytes
        w1 = GGUFWriter()
        w1.add("general.architecture", "qwen4exp")
        w1.add("split.count", 2, "u16")
        w1.add("split.no", 0, "u16")
        w1.add_f32("blk.0.attn_norm.weight", self.a)
        self.s1 = w1.write(t / "m-00001-of-00002.gguf")
        w2 = GGUFWriter()
        w2.add("split.count", 2, "u16")
        w2.add("split.no", 1, "u16")
        w2.add_raw("blk.1.attn_norm.weight", [32, 4], "F32", self.b.tobytes())
        self.s2 = w2.write(t / "m-00002-of-00002.gguf")

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_match_the_shard_bytes(self):
        m = S.SourceModel([self.s1, self.s2])
        self.assertEqual(m.bytes("blk.0.attn_norm.weight").view(np.float32).tobytes(), self.a.tobytes())
        self.assertEqual(m.bytes("blk.1.attn_norm.weight").tobytes(), self.b.tobytes())

    def test_repeat_and_interleaved_reads_agree(self):
        m = S.SourceModel([self.s1, self.s2])
        first = m.bytes("blk.0.attn_norm.weight")
        m.bytes("blk.1.attn_norm.weight")                      # the shared handle moves between reads
        self.assertEqual(m.bytes("blk.0.attn_norm.weight").tobytes(), first.tobytes())

    def test_bytes_len_returns_the_prefix(self):
        m = S.SourceModel([self.s1, self.s2])
        self.assertEqual(m.bytes_len("blk.0.attn_norm.weight", 64).tobytes(),
                         m.bytes("blk.0.attn_norm.weight")[:64].tobytes())

    def test_reads_do_not_map_the_shards(self):
        with mock.patch.object(np, "memmap", side_effect=AssertionError("source read mapped a file")):
            m = S.SourceModel([self.s1, self.s2])
            self.assertEqual(m.bytes("blk.0.attn_norm.weight").view(np.float32).tobytes(), self.a.tobytes())
            self.assertEqual(m.bytes("blk.1.attn_norm.weight").tobytes(), self.b.tobytes())

    def test_returned_array_is_read_only(self):
        m = S.SourceModel([self.s1, self.s2])
        raw = m.bytes("blk.1.attn_norm.weight")
        self.assertFalse(raw.flags.writeable)
        with self.assertRaises(ValueError):
            raw[0] = 0

    def test_close_releases_the_handles(self):
        m = S.SourceModel([self.s1, self.s2])
        m.bytes("blk.0.attn_norm.weight")
        handles = list(m._handles.values())
        self.assertEqual(len(handles), 1)
        m.close()
        self.assertTrue(all(h.closed for h in handles))
        self.assertEqual(m._handles, {})
        m.close()                                              # idempotent

    def test_truncated_shard_names_the_file(self):
        m = S.SourceModel([self.s1, self.s2])                  # planned while the shard was whole
        data = self.s2.read_bytes()
        self.s2.write_bytes(data[:-64])                        # the file shrinks after the plan
        with self.assertRaises(S.ConvertError) as e:
            m.bytes("blk.1.attn_norm.weight")
        self.assertIn("m-00002-of-00002.gguf", str(e.exception))


class QuantizedToBf16Test(unittest.TestCase):
    def test_chunks_give_the_whole_tensors_bytes(self):
        import numpy as np

        import ggufq
        import model_sections as S

        rng = np.random.default_rng(1)
        keep = S.BF16_CHUNK_VALUES
        self.addCleanup(setattr, S, "BF16_CHUNK_VALUES", keep)
        for name in ("Q3_K", "Q8_0", "IQ2_S"):
            block, block_bytes = ggufq.GGML_QUANT_SIZES[ggufq.GGMLQuantizationType[name]]
            raw = rng.integers(0, 256, size=(64, block_bytes), dtype=np.uint8)
            # finite block scales: every 16-bit half float of the scale fields set to 0.5
            half = np.frombuffer(np.float16(0.5).tobytes(), dtype=np.uint8)
            if name == "Q8_0":
                raw[:, :2] = half
            elif name == "Q3_K":
                raw[:, -2:] = half
            elif name == "IQ2_S":
                raw[:, :2] = half
            whole = S.bf16_bytes(raw, name)
            S.BF16_CHUNK_VALUES = block * 5
            data, _, worst = S.quantized_to_bf16(raw, name)
            S.BF16_CHUNK_VALUES = keep
            self.assertEqual(bytes(data), whole, name)
            self.assertTrue(np.isfinite(worst), name)


if __name__ == "__main__":
    unittest.main()
