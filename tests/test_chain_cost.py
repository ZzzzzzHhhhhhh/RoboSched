"""Small independent control cases for the closed-loop model."""
from __future__ import annotations

import itertools
import unittest
from functools import lru_cache

from robosched.core.chain_cost import ReplicaTime, ServiceTime, chain_slots, worker_budget


class ReplicaTimeTest(unittest.TestCase):
    @staticmethod
    def lane(*trace):
        return dict(batches=len(trace), requests=sum(r[4] for r in trace), batch_timing=list(trace))

    def test_callback_union_across_replicas(self):
        a = self.lane([1, 2, 3, 6, 2], [8, 8, 8, 10, 1])
        b = self.lane([3, 3, 4, 5, 1], [5, 5, 5, 7, 2])
        c = self.lane([4, 4, 4, 6, 1])
        clock = ReplicaTime.measure(origin=1, elapsed=10, outer=11, width=2,
                                    servers=[a, b, c, self.lane()])
        self.assertEqual(clock.queries, 7)
        self.assertEqual(clock.active, (2, 4, 0, 2, 0))
        self.assertEqual(clock.before + sum(clock.active) + clock.after, 11)
        self.assertEqual(clock.covered, 6)
        self.assertEqual(clock.busy, 10)
        self.assertEqual(clock.empty_share, 2.5)
        self.assertIsNone(clock.lanes[-1])

    def test_validate_each_replica_before_merging(self):
        a = self.lane([0, 1, 1, 4, 1])
        b = self.lane([0, 1, 1, 4, 1], [2, 2, 3, 5, 1])
        for servers in ([], [self.lane()], [a, b], [a, dict(a, batches=0)], [a, dict(a, requests=2)]):
            with self.assertRaises(ValueError):
                ReplicaTime.measure(origin=0, elapsed=8, outer=8, width=3, servers=servers)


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

    def test_worker_occupancy_is_duration_weighted(self):
        clock = ServiceTime.measure(origin=0, elapsed=10, outer=10, calls=2, queries=3,
                                    width=2, trace=[[1,1,1,2,2],[3,3,3,6,1]])
        def row(i, s, count):
            return dict(worker_id=i, metadata=dict(
                robosched_service=dict(service_s=s, queries=count, settle_s=.1, sim_s=1.5),
                robosched_sim=dict(build_s=.1, reset_s=.2), inference_wait_s=4.5,
                robosched_clock=dict(start=0, ready=.5, request=1., reply=2, end=8)
            ), records=[dict(metrics=dict(sim_wait_s=.25))])
        a, b = row(0, 2., 2), row(1, 1., 1)
        parts = worker_budget([a, b], clock, 2)
        self.assertEqual(parts["service"], 5)
        self.assertEqual(parts["first_connection"], 1)
        self.assertEqual(parts["wait_and_ipc"], 3.5)
        self.assertEqual(parts["outside_episode"], 4)
        self.assertAlmostEqual(sum(parts.values()), 20)
        for invalid in (row(0, 1., 1), row(1, 1.1, 1), row(2, 1., 1), row(1, 10., 1)):
            with self.assertRaises(ValueError):
                worker_budget([a, invalid], clock, 2)
