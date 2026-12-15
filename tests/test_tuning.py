import sys
import unittest
from pathlib import Path
from unittest.mock import patch

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
with patch.object(sys, "path", [str(EXAMPLES), *sys.path]):
    from tune import plan, rank


def measurement(seconds, cpu, batch=8, queries=80, calls=12):
    return dict(seconds=seconds, cpu_s=cpu, queries=queries, batch=batch, calls=calls)


class TestTuning(unittest.TestCase):
    def test_mirrored_and_disjoint(self):
        jobs = plan([16,24,32], ["split","occupancy"], 42, 2, 4, 24)
        self.assertEqual(len(jobs), 1+4*(2+3*2))
        self.assertEqual(jobs[0]["episode_start"], 0)
        ids = [(j["simulation"], j["scheduler"], j["workers"]) for j in jobs[1:]]
        self.assertEqual(ids[:8], ids[8:16][::-1])
        self.assertEqual(ids[16:24], ids[24:][::-1])
        self.assertEqual(len(set(ids)), 8)
        self.assertEqual({j["episode_start"] for j in jobs[1:]}, {42,44,46,48})

    def test_invalid_plan(self):
        args = dict(widths=[4], rules=["split"], start=0, episodes=1, rounds=2, anchor=4)
        for fields in (dict(widths=[]), dict(widths=[4,4]), dict(widths=[0]), dict(rules=[]),
                       dict(rules=["bad"]), dict(start=-1), dict(rounds=3), dict(episodes=25),
                       dict(start=49)):
            with self.assertRaises(ValueError):
                plan(**(args | fields))

    def test_elapsed_time_beats_utilization_and_uses_all_blocks(self):
        fresh = "fresh", "split", 16
        wide = "optimized", "split", 32
        small = "optimized", "split", 16
        blocks = [{fresh:measurement(45,200), wide:measurement(30,100,calls=10), small:measurement(35,95)},
                  {fresh:measurement(50,200), wide:measurement(40,100,calls=10), small:measurement(34,95)}]
        best = rank(blocks)
        self.assertEqual(best["recommended_flags"][-1], "16")
        self.assertAlmostEqual(best["candidates"][0]["speedup_over_fresh"], 95/69)
        self.assertEqual(best["candidates"][0]["faster_than_fresh"], 2)
        blocks[0][small] = measurement(37,90)
        self.assertEqual(rank(blocks)["recommended_flags"][-1], "32")
        self.assertEqual(rank(blocks, tolerance_pct=2)["recommended_flags"][-1], "16")

    def test_no_recommendation_from_incomplete_or_invalid_measurements(self):
        fresh = "fresh", "split", 8
        best = "optimized", "split", 8
        b = {fresh:measurement(20,15), best:measurement(15,10)}
        for blocks in ([], [b], [b,{}], [b,b | {best:measurement(0, 1)}],
                       [b, b | {best:measurement(float("nan"), 2)}],
                       [b, b | {best:measurement(1, 1, queries=1000)}],
                       [{best:b[best]}] * 2):
            with self.assertRaises(ValueError):
                rank(blocks)
