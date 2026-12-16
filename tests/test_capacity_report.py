import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from robosched.core.chain_cost import ServiceTime

HERE = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    import capacity_report as report


class TestCapacityReport(unittest.TestCase):
    def test_count_and_elapsed(self):
        c = ServiceTime(32, 10, 20, 8, 2, 2, 5, 20, 3, 15)
        self.assertEqual(report.counts([2]*10, [8, 6, 6], c),
                         dict(unlimited_workers=3, same_workers_lower_bound=8, same_assignment=8, observed=10))
        self.assertEqual(report.counts([2]*10, [2]*10, c)["same_workers_lower_bound"], 3)
        y = report.fill_cost(c, 8)
        self.assertEqual(y["best_case_s"], 21)
        self.assertEqual(y["ratio_ceiling"], 32/21)
        self.assertEqual(y["mean_ms_needed_for_2x_at_count_bound"], 1375)
        for loads in ([15, 5], [0], [5]*3, [7, 7, 6]):
            with self.assertRaises(ValueError):
                report.counts([2]*10, loads, c)

    def test_two_stages(self):
        p = report.scenario([2]*10, 8, 2, 4, 2, 4, 8, 20)
        self.assertEqual((p["saturated_workers"], p["same_chain_interval_us"]), (16, 8))
        self.assertEqual((p["fewest_calls"], p["fewest_calls_s"]), (3, 22/1e6))
        self.assertEqual((p["fastest_calls"], p["fastest_s"]), (4, 18/1e6))
        self.assertEqual((p["work_budget_calls"], p["work_budget_s"]), (3, 22/1e6))

    def test_individual_returns(self):
        with TemporaryDirectory() as d:
            path = Path(d)

            def write(rows):
                data = [dict(result=dict(item_id=k, worker_id=w,
                        metadata=dict(robosched_service=dict(return_us=g)))) for k, w, g in rows]
                (path/"completed.jsonl").write_text("\n".join(map(json.dumps, data)))
                return report.demands(path, {"a": 2, "b": 2}, 2)

            self.assertEqual(write([("a", 0, [6]), ("b", 0, [1])]), ([4, 0], [6, 1]))
            for k, w, g in [("b", 1, [-2]), ("b", 2, [0]), ("a", 1, [0]), ("b", 0, [False])]:
                with self.assertRaises(ValueError):
                    write([("a", 0, [2]), (k, w, g)])
            with self.assertRaises(ValueError):
                write([("a", 0, []), ("b", 1, [0, 4])])
