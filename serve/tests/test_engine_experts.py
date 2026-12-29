"""basalt_effective's `experts` block: from the engine's INFO words and a request's lookup counts."""
import unittest

from serve.service_finish import engine_experts


class EngineExpertsTest(unittest.TestCase):
    def test_placement_and_rates(self):
        info = {"spill_total": 16384, "expert_slots": 1638, "ram_experts_mib": 47923, "spill_experts": 8360,
                "spill_bytes": 58948911104}
        got = engine_experts(info, {"hit_rate": 0.91, "pcie_share": None, "ssd_share": 0.02})
        self.assertEqual(got, {"total": 16384, "vram_slots": 1638, "vram_pct": 10.0, "ram_gib": 46.8, "ssd": 8360,
                               "ssd_gib": 54.9, "hit_rate": 0.91, "ssd_share": 0.02})

    def test_all_resident_counts_no_more_than_the_experts(self):
        self.assertEqual(engine_experts({"spill_total": 640, "expert_slots": 700}, None)["vram_pct"], 100.0)

    def test_a_model_without_experts_has_none(self):
        self.assertIsNone(engine_experts({"spill_total": 0, "kv": "int8"}, {"hit_rate": None}))
        self.assertIsNone(engine_experts({}, None))


if __name__ == "__main__":
    unittest.main()
