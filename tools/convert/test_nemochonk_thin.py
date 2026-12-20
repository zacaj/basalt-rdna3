"""Tests for the pure parts of tools/convert/nemochonk_thin.py: the row reorder that turns the GGUF's [step][head][row] projections
into the pack's [head][step][row], the port logits recovered from the activated values the GGUF stores, and BF16 rounding.
The whole conversion needs the 95B GGUF: see tools/mistral5_gguf_check.py and `convert.py --verify PACK --gguf FILE`."""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import nemochonk_thin as N  # noqa: E402


class Reorder(unittest.TestCase):
    def test_step_major_to_head_major(self):
        steps, heads, per = 3, 4, 2
        a = np.arange(steps * heads * per)[:, None] * np.ones((1, 5), dtype=np.int64)
        b = N.reorder_rows(a, steps, heads, per)
        for s in range(steps):
            for h in range(heads):
                for r in range(per):
                    self.assertEqual(b[(h * steps + s) * per + r, 0], (s * heads + h) * per + r)

    def test_one_step_is_the_identity(self):
        a = np.arange(24).reshape(8, 3)
        self.assertTrue((N.reorder_rows(a, 1, 8, 1) == a).all())


class Ports(unittest.TestCase):
    def test_logit_inverts_sigmoid(self):
        x = np.array([-9.5, -2.9531, 0.0, 1.27, 6.0])
        p = 1.0 / (1.0 + np.exp(-x))
        np.testing.assert_allclose(N.logit(p), x, atol=1e-9)

    def test_write_is_twice_the_sigmoid(self):
        z = np.array([-3.4219, 0.5])
        stored = 2.0 / (1.0 + np.exp(-z))
        np.testing.assert_allclose(N.logit(stored / 2.0), z, atol=1e-9)

    def test_retention_diagonal(self):
        z = np.array([-5.3125, -0.9258, 2.0])   # retain_logit
        ret = 1.0 - N.MAX_FORGET / (1.0 + np.exp(z))   # 1 - max_forget sigmoid(-z)
        np.testing.assert_allclose(-N.logit((1.0 - ret) / N.MAX_FORGET), z, atol=1e-9)

    def test_exact_zero_and_one_are_clamped_not_infinite(self):
        x = N.logit(np.array([0.0, 1.0]))
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(list(x), [-N.LOGIT_CLAMP, N.LOGIT_CLAMP])


class Bf16(unittest.TestCase):
    def test_round_to_nearest_even(self):
        x = np.array([1.0, 1.00390625, 1.01171875, -2.5, 0.0], dtype=np.float32)   # 1 + 2^-8 ties to even, 1 + 3 * 2^-8 up
        u = np.frombuffer(N.bf16_bytes(x), dtype="<u2").astype(np.uint32) << 16
        back = u.view("<f4")
        np.testing.assert_array_equal(back, np.array([1.0, 1.0, 1.015625, -2.5, 0.0], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
