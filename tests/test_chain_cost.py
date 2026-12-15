"""Small independent control cases for the closed-loop model."""
from __future__ import annotations

import itertools
import unittest
from functools import lru_cache

from robosched.core.chain_cost import ServiceTime, chain_slots


def exact(width, spacing):
    @lru_cache(None)
    def solve(state):
        if not state:
            return 0
        ready = [i for i, (_, t) in enumerate(state) if not t]
        best = float("inf")
        for count in range(1 if ready else 0, min(len(ready), width) + 1):
            for batch in itertools.combinations(ready, count):
                new = tuple(sorted((q - (i in batch), spacing-1 if i in batch else max(0, t-1))
                                   for i, (q, t) in enumerate(state) if q > 1 or i not in batch))
                best = min(best, 1 + solve(new))
        return best
    return solve


class TestChainCost(unittest.TestCase):
    def test_formula_against_independent_exhaustive_search(self):
        for width, spacing in itertools.product(range(1, 5), range(1, 5)):
            solve = exact(width, spacing)
            for n in range(6):
                for demands in itertools.combinations_with_replacement(range(1, 4), n):
                    expected = solve(tuple((q, 0) for q in demands))
                    self.assertEqual(expected, chain_slots(demands, width, spacing),
                                     (width, spacing, demands))

    def test_empty_and_invalid_demands(self):
        self.assertEqual(chain_slots([], 1), 0)
        for w in (0, -1, True, 1.25):
            for args in (([w], 4), ([1], w), ([2], 8, w)):
                with self.assertRaises(ValueError):
                    chain_slots(*args)

    def test_barrier_relaxation(self):
        self.assertEqual(chain_slots([5] * 4, 4, 3), 13)
        self.assertEqual(chain_slots([5] * 13, 4, 3), 17)
        self.assertEqual(chain_slots([8, 1, 1, 1], 4), 8)
        self.assertEqual(chain_slots([1] * 4, 4), 1)

    def test_wall_and_service_decomposition(self):
        config = dict(origin=1, elapsed=11, outer=12, calls=2, queries=6, width=4,
                      trace=[[2, 3, 4, 7, 2], [6, 8, 8, 10, 4]])
        base = ServiceTime.measure(**config)
        self.assertEqual((base.before, base.collect, base.idle, base.busy, base.after),
                         (2, 1, 1, 5, 3))
        self.assertEqual(base.empty_share, 1.5)
        self.assertEqual(base.fill, .75)
        change = ServiceTime.measure(**dict(config, outer=14, calls=3,
                                            trace=[[1, 1, 1, 3, 2], [1, 3, 3, 4, 1],
                                                   [3, 4, 5, 8, 3]]))
        self.assertAlmostEqual(sum(base.savings(change).values()), -2)
        for bad in (dict(calls=3), dict(width=3), dict(outer=1), dict(queries=5),
                    dict(elapsed=1), dict(origin=3),
                    dict(trace=[config["trace"][0], [3, 5, 5, 8, 4]])):
            with self.assertRaises(ValueError):
                ServiceTime.measure(**dict(config, **bad))
