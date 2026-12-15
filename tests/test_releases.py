"""A solo-ready cut is exact for a *grid* of homogeneous service opportunities."""
from __future__ import annotations

from itertools import combinations_with_replacement
import random
import unittest

from robosched.core.calendar import Opportunity, assign_calendar
from robosched.core.chain_cost import chain_slots
from robosched.core.releases import ReleaseGrid, latest_opening


class TestReleases(unittest.TestCase):
    def test_colliding_last_window(self):
        # A naive maximum of volume and isolated finish times predicts seven.
        # One of the warm chains needs ticks 0,3,6. The new one cannot use 3,6.
        warm = ReleaseGrid([3, 2], 1, 3)
        limit = warm.admit(2, 7)
        self.assertEqual(limit.latest, 2)
        self.assertIn((limit.start, limit.spare), [(3, 1), (6, 0)])
        self.assertEqual(latest_opening([3, 2], 2, 1, 3, 7), 2)
        case = ReleaseGrid([3, 2, 2], 1, 3, releases=[0, 0, 3])
        self.assertEqual(case.finish().ticks, 8)
        self.assertEqual(case.missed(7), 1)
        self.assertEqual(case.missed(8), 0)

    def test_limit_can_allow_delayed_opening(self):
        grid = ReleaseGrid([6, 5, 5], 2, 2)
        self.assertEqual(grid.finish().ticks, 11)
        self.assertEqual(grid.admit(4, 11).latest, 4)
        self.assertIsNone(grid.admit(7, 11))
        self.assertIsNone(grid.admit(1, 8))
        self.assertEqual(ReleaseGrid([], 3, 5).admit(1, 1).latest, 0)

    def test_grid_recovers_all_ready_result(self):
        for q in combinations_with_replacement(range(1, 5), 5):
            for b in range(1, 4):
                for d in range(1, 4):
                    grid = ReleaseGrid(q, b, d)
                    optimum = chain_slots(q, b, d)
                    self.assertEqual(grid.finish().ticks, optimum)
                    for t in range(optimum-1, optimum+4):
                        gate = grid.admit(2, t)
                        self.assertEqual(gate.latest if gate else None, latest_opening(q, 2, b, d, t))

    def test_against_a_different_schedule_algorithm(self):
        rng = random.Random(1197)
        for _ in range(250):
            b, d, n = rng.randrange(1, 5), rng.randrange(1, 6), rng.randrange(1, 10)
            a, q = ([rng.randrange(0, upper) for _ in range(n)] for upper in (9, 6))
            t = rng.randrange(0, 30)
            slots = [Opportunity(i, b, i+d) for i in range(t)]
            served = assign_calendar(q, slots, releases=a).completed_requests
            grid = ReleaseGrid(q, b, d, releases=a)
            self.assertEqual(grid.missed(t), sum(q)-served)
            extra = rng.randrange(1, 6)
            budget = rng.randrange(extra)
            gate = grid.admit(extra, t, budget=budget)
            for start in (0, t) if gate is None else (gate.latest, gate.latest+1):
                tail = assign_calendar(q+[extra], slots, releases=a+[start]).unserved
                self.assertEqual(sum(tail) <= budget, gate is not None and start <= gate.latest)

    def test_compression_and_validation(self):
        n = 10**14
        large = ReleaseGrid([2*n, n, 0], n, n, releases=[n, n, 0])
        ticks = 2*n*n + 1
        self.assertEqual(large.finish().ticks, ticks)
        self.assertEqual(large.missed(ticks-1), 1)
        self.assertEqual(large.admit(1, ticks).latest, ticks-1)
        self.assertEqual(ReleaseGrid([], 2).finish().ticks, 0)
        for args in [([True], 1), ([1.1], 1), ([1], -1), ([], 1, False)]:
            with self.assertRaises(ValueError):
                ReleaseGrid(*args)
        with self.assertRaises(ValueError):
            ReleaseGrid([1], 1, releases=[1, 0])
        with self.assertRaises(ValueError):
            large.missed(-1)
        with self.assertRaises(ValueError):
            large.admit(4, 5, budget=4)
        with self.assertRaises(ValueError):
            latest_opening([-1], 2, 1, 1, 1)


if __name__ == "__main__":
    unittest.main()

