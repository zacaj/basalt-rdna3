#!/usr/bin/env python3
"""--splice BASE --experts-from DONOR on small synthetic packs: only the experts and what describes them change."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from convert_splice import splice_experts_from  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

ROWS, WIDTH = 4, 8


def router(order) -> np.ndarray:
    rows = np.random.default_rng(1).standard_normal((ROWS, WIDTH)).astype(np.float32)[list(order)]
    return (rows.view(np.uint32) >> 16).astype(np.uint16)


def write_pack(path: Path, sections: dict, kv: dict | None = None, order=range(ROWS), extra: dict | None = None):
    bf16 = router(order).tobytes()
    index = ("# dense index v3\n# align 64 pool %d tensors 1\nblk.0.ffn_gate_inp.weight 0 4 0 %d 0 %d %d %d 0 0 1\n"
             % (len(bf16), len(bf16), len(bf16), WIDTH, ROWS))
    meta = {"name": path.stem, "gguf_kv": {"general.architecture": "qwen4exp", **(kv or {})}, **(extra or {})}
    w = ModelWriter(str(path))
    w.add_bytes("dense", bf16)
    w.add_bytes("dense.index", index.encode())
    for name, data in sections.items():
        w.add_bytes(name, data)
    w.add_bytes("meta", json.dumps(meta).encode())
    w.close()


def graft(base: Path, donor: Path, out: Path):
    splice_experts_from(types.SimpleNamespace(splice=str(base), experts_from=str(donor), out=str(out), force=False, name=None))
    m = ModelFile(str(out))
    return m, json.loads(m.read("meta"))


class ExpertsFrom(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        for name in ("base.gguf", "donor.gguf", "ple.gguf"):
            (d / name).write_bytes(name.encode())
        shard = lambda n: {"path": n, "bytes": len(n), "header_bytes": 4, "header_fnv1a64": 7}
        role = lambda i, off: [i, off, 4, 1]
        self.thin_base = d / "thin.basalt"
        write_pack(self.thin_base, {"experts.layout": b"base layout", "hc8": b"hc"}, kv={"prism.old": 1}, extra={
            "external": {"kind": "gguf", "format": 1, "shards": [shard("base.gguf"), shard("ple.gguf")],
                         "experts": {"n_expert": ROWS, "layers": {"0": [role(0, 0), role(0, 1), role(0, 2)]}}}})
        self.gguf_donor = d / "gguf-donor.basalt"
        write_pack(self.gguf_donor, {"experts.layout": b"trellis layout"}, kv={"prism.hadamard.block_size": 128}, extra={
            "external": {"kind": "gguf", "format": 1, "shards": [shard("donor.gguf"), shard("ple.gguf")],
                         "experts": {"n_expert": ROWS, "layers": {"0": [role(0, 3), role(0, 4), role(1, 5)]}}}})
        self.section_donor = d / "section-donor.basalt"
        write_pack(self.section_donor, {"experts.layout": b"exl3 layout", "experts": b"E" * 5000}, extra={"exl3": {"bits": 4}})

    def assert_base_bytes(self, out: ModelFile, base: Path):
        b = ModelFile(str(base))
        for name in b.names():
            if name not in ("meta", "experts", "experts.layout"):
                self.assertEqual(out.sections[name][2], b.sections[name][2], name)

    def test_section_donor_on_thin_base(self):
        out, meta = graft(self.thin_base, self.section_donor, self.dir / "out.basalt")
        self.assert_base_bytes(out, self.thin_base)
        self.assertEqual(out.read("experts"), b"E" * 5000)
        self.assertEqual(out.read("experts.layout"), b"exl3 layout")
        self.assertNotIn("experts", meta["external"])
        self.assertEqual([s["path"] for s in meta["external"]["shards"]], ["base.gguf", "ple.gguf"])
        self.assertEqual(meta["exl3"], {"bits": 4})
        self.assertNotIn("prism.old", meta["gguf_kv"])

    def test_gguf_donor_stays_in_its_gguf(self):
        sub = self.dir / "sub"
        sub.mkdir()
        out, meta = graft(self.thin_base, self.gguf_donor, sub / "out.basalt")
        self.assert_base_bytes(out, self.thin_base)
        self.assertNotIn("experts", out.sections)
        ext = meta["external"]
        # the donor's own shard is appended, the one both name is shared, and names are relative to the new pack
        self.assertEqual([s["path"] for s in ext["shards"]], ["../base.gguf", "../ple.gguf", "../donor.gguf"])
        self.assertEqual([r[0] for r in ext["experts"]["layers"]["0"]], [2, 2, 1])
        self.assertEqual(meta["gguf_kv"]["prism.hadamard.block_size"], 128)
        self.assertNotIn("prism.old", meta["gguf_kv"])

    def test_gguf_donor_needs_a_thin_base(self):
        with self.assertRaises(SystemExit):
            graft(self.section_donor, self.gguf_donor, self.dir / "out.basalt")
        self.assertFalse((self.dir / "out.basalt").exists())

    def test_another_expert_order_is_refused(self):
        moved = self.dir / "moved.basalt"
        write_pack(moved, {"experts.layout": b"l", "experts": b"E"}, order=(1, 0, 2, 3))
        with self.assertRaises(SystemExit):
            graft(self.thin_base, moved, self.dir / "out.basalt")
        self.assertFalse((self.dir / "out.basalt").exists())


if __name__ == "__main__":
    unittest.main()
