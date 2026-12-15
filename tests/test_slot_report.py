import sys
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

from robosched.core.calendar import Opportunity
from robosched.core.slot_work import slot_ranks, slot_capacity

from test_slot_work import all_placements

HERE = Path(__file__).resolve().parents[1] / "examples/libero_sipb"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    from slot_report import no_idle, packed_ranks, scenario


class TestSlotReport(unittest.TestCase):
    def test_exact_homogeneous_grid_reduction(self):
        for n, b, d in product(range(1, 15), range(1, 5), range(1, 6)):
            rows = [Opportunity(t, b, t+d) for t in range(n)]
            self.assertEqual(slot_ranks(rows, 17), packed_ranks(n, b, d, 17))

    def test_irregular_jobs_interval_contains_optimum(self):
        for q in ([3, 3, 2, 2, 2], [2, 3, 3, 1, 1], [1, 2, 3], [4]*6):
            for b, s, g in product(range(1, 5), range(1, 4), range(4)):
                report = no_idle(q, b, s, g)
                slots = [Opportunity(i*s, b, i*s+s+g) for i in range((sum(q)+b-1)//b)]
                exact = None
                for k in range(1, len(q)+1):
                    r = slot_ranks(slots, k)
                    if any(slot_capacity(w, r).missed == 0 for w in all_placements(q, k)):
                        exact = k
                        break
                self.assertEqual(report["attainable"], exact is not None)
                if exact:
                    self.assertLessEqual(report["min_workers_low"], exact)
                    self.assertGreaterEqual(report["min_workers_high"], exact)

    def test_noninteger_return_and_extra_workers(self):
        example = scenario([3]*6, [6, 3, 3, 3, 3], 2, 10, 1)
        self.assertEqual(example["min_workers_low"], 6)
        self.assertEqual(example["steady_workers"], 4)
        self.assertEqual(example["unlimited_us"], 90)
        self.assertGreater(example["fixed_placement_us"], 90)
        self.assertEqual(example["fixed_debt"], 1)
        self.assertFalse(no_idle([19, 1, 2], 2, 5, 0)["attainable"])

