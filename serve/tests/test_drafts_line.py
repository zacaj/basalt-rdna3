"""The DRAFTS line printed before DONE: its parse, its pairing with the DONE it belongs to, and the response timings."""
import unittest

from serve.engine.process_lines import DraftsPairing, drafts_figures, merge_drafts
from serve.service_core import request_timings


class _Pump(DraftsPairing):
    """The pump thread's and the consumer's share of the state, without a process behind it."""


class DraftsLineTest(unittest.TestCase):
    def test_parse(self):
        f = drafts_figures("DRAFTS 3 2 4 10 2/3,2/3,1/2,1/2")
        self.assertEqual(f["depth"], {"min": 2, "max": 4, "rounds": 3, "avg": 3.333})
        self.assertEqual(f["pos"], [[2, 3], [2, 3], [1, 2], [1, 2]])

    def test_no_rounds_or_garbage_is_none(self):
        self.assertIsNone(drafts_figures("DRAFTS 0 0 0 0 -"))
        self.assertIsNone(drafts_figures(None))
        self.assertIsNone(drafts_figures("DRAFTS 2 1 2 3 x/y"))

    def test_pairs_with_the_done_after_it(self):
        p = _Pump()
        done_a = "DONE 5 5 1.0 2.0 length 4 4 0 0 0 0 0 0.0 0 0 1"
        done_b = "DONE 9 9 1.0 2.0 length 0 0 0 0 0 0 0 0.0 0 0 1"
        p._note_drafts_line("DRAFTS 1 4 4 4 3/4,1/1")
        p._pair_drafts(done_a)                 # request A: its DRAFTS line came first
        p._pair_drafts(done_b)                 # request B: no DRAFTS line (a cancelled run prints none)
        self.assertEqual(p._take_drafts(done_b), None)
        self.assertEqual(p._take_drafts(done_a), "DRAFTS 1 4 4 4 3/4,1/1")
        self.assertEqual(p._take_drafts(done_a), None)   # taken once


class SlotDraftsTest(unittest.TestCase):
    def test_bdrafts_waits_by_slot_for_its_bdone(self):
        p = _Pump()
        p._note_bdrafts_line("BDRAFTS 1 2 3 4 7 2/2,1/2,1/2,0/1")
        p._note_bdrafts_line("BDRAFTS 0 1 4 4 4 3/4")
        self.assertEqual(p._take_slot_drafts(1), "DRAFTS 2 3 4 7 2/2,1/2,1/2,0/1")
        self.assertIsNone(p._take_slot_drafts(1))        # taken once
        self.assertEqual(drafts_figures(p._take_slot_drafts(0))["depth"]["rounds"], 1)
        self.assertIsNone(p._take_slot_drafts(5))

    def test_merge_adds_a_solo_run_and_a_slot_run(self):
        a = drafts_figures("DRAFTS 1 4 4 4 3/4,1/1")
        b = drafts_figures("DRAFTS 2 2 3 5 1/2,1/2,0/1")
        m = merge_drafts(a, b)
        self.assertEqual(m["depth"], {"min": 2, "max": 4, "rounds": 3, "avg": 3.0})
        self.assertEqual(m["pos"], [[4, 6], [2, 3], [0, 1]])
        self.assertEqual(merge_drafts(None, b), b)
        self.assertIsNone(merge_drafts(None, None))


class DraftsInTimingsTest(unittest.TestCase):
    def test_timings_carry_depth_and_position(self):
        last = {"prompt_ms": 10.0, "decode_ms": 100.0, "generated": 5, "drafts_offered": 6, "drafts_accepted": 3,
                "draft_depth": {"min": 2, "max": 4, "rounds": 3, "avg": 3.333}, "draft_pos": [[2, 3], [1, 2]]}
        t = request_timings(10, 5, last)
        self.assertEqual(t["draft_depth"]["rounds"], 3)
        self.assertEqual(t["draft_pos"], [[2, 3], [1, 2]])

    def test_timings_omit_them_when_absent(self):
        t = request_timings(10, 5, {"prompt_ms": 10.0, "decode_ms": 100.0, "generated": 5})
        self.assertNotIn("draft_depth", t)
        self.assertNotIn("draft_pos", t)


if __name__ == "__main__":
    unittest.main()
