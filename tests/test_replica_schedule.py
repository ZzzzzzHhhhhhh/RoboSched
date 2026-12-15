"""Independent enumeration with idle, deliberately partial and simultaneous calls."""
import itertools
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from robosched.core.replica_schedule import fastest_replica_period, fixed_partition, replica_bounds
from robosched.core.return_schedule import fastest_period

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "examples/libero_sipb"), *sys.path]):
    from compare import check_returns
    from replicas import capacity


def unrestricted(k, r, b, s, g):
    """Remaining occupation times of individual replicas and individual worlds.

    Only sort the two vectors to discard permutations of identical IDs.
    Unlike the implementation, every feasible packing is considered here.
    """
    root = ((0,) * k, (0,) * r)
    ids = {root: 0}
    todo = [root]
    edges = []

    def tick(values, n, duration):
        return tuple(sorted([duration - 1] * n + [max(0, v - 1) for v in values[n:]]))

    while todo:
        state = todo.pop()
        clients, replicas = state
        for calls in range(min(replicas.count(0), clients.count(0)) + 1):
            for q in range(calls, min(calls * b, clients.count(0)) + 1):
                target = (tick(clients, q, s + g), tick(replicas, calls, s))
                if target not in ids:
                    ids[target] = len(ids)
                    todo.append(target)
                edges.append((ids[state], ids[target], q))
    return len(ids), edges


def check_rate(rate, n, edges):
    """A larger achievable mean would leave a positive-weight cycle."""
    upper = [0] * n
    for _ in range(n):
        changed = False
        for u, v, requests in edges:
            candidate = upper[u] + rate.denominator * requests - rate.numerator
            if candidate > upper[v]:
                upper[v] = candidate
                changed = True
        if not changed:
            return True
    return False


def compositions(n, r):
    if r == 1:
        yield (n,)
    else:
        for i in range(n+1):
            for rest in compositions(n-i, r-1):
                yield (i, *rest)


def replay(plan):
    # Cross enough boundaries to cover any repeated-window constraints.
    d = plan.service + plan.gap
    loops = 2 + (d + plan.ticks - 1) // plan.ticks + plan.clients
    next_client = [0] * plan.clients
    next_replica = [0] * plan.replicas
    requests = 0
    last = 0
    for start, lane, ids in plan.batches(loops):
        if not last <= start < loops * plan.ticks or next_replica[lane] > start:
            return False
        if not 0 < len(ids) <= plan.width:
            return False
        last = start
        next_replica[lane] = start + plan.service
        for i in ids:
            if next_client[i] > start:
                return False
            next_client[i] = start + d
        requests += len(ids)
    return all(next_client) and plan.rate == Fraction(requests, loops * plan.ticks)


class ReplicaTest(unittest.TestCase):
    def test_return_counts_and_elapsed_time(self):
        proto = dict(return_clock="reply-to-request-us-v1")
        stats = dict(queries=3, gap_count=2, return_us=[100, 200])
        rows = [dict(metadata=dict(robosched_clock=dict(request=0, end=.001),
                                   inference_wait_s=.0007, robosched_service=stats))]
        check_returns(proto, rows)
        with self.assertRaises(ValueError):
            check_returns({}, rows)
        for value in ([100], [100, 210], [-1, 1], [True, 0], None):
            stats["return_us"] = value
            with self.assertRaises(ValueError):
                check_returns(proto, rows)

    def test_report_marks_partial_band(self):
        numbers = capacity(24, 2, 8, 10000, 2000)
        self.assertEqual(numbers["flexible_queries_s"], 1600.)
        self.assertAlmostEqual(numbers["ideal_ratio_to_even"], 1.2)
        self.assertNotIn("flexible_queries_s", capacity(9, 3, 2, 2, 1))
        precise = capacity(9, 3, 2, 2, 1, show_pattern=True)
        self.assertEqual(precise["flexible_queries_s"], 2750000.)

    def test_independent_small_schedules(self):
        count = 0
        for r, b, s, g in itertools.product(range(1, 4), range(1, 4), range(1, 4), range(3)):
            k0 = b * ((r*(s+g) + s - 1)//s)
            for k in range(1, min(10, k0+1)+1):
                args = k, r, b, s, g
                plan = fastest_replica_period(*args)
                bounds = replica_bounds(*args)
                self.assertTrue(replay(plan), args)
                self.assertTrue(bounds.lower <= plan.rate <= bounds.upper)
                self.assertEqual(plan.rate == Fraction(r*b, s), k >= k0)
                self.assertTrue(check_rate(plan.rate, *unrestricted(*args)), args)
                count += 1
        self.assertGreater(count, 400)

    def test_balanced_static_split_can_lose_to_an_unbalanced_one(self):
        counts, rate = fixed_partition(24, 2, 8, 10, 2)
        self.assertEqual(counts, (16, 8))
        self.assertEqual(rate, Fraction(22, 15))
        plan = fastest_replica_period(24, 2, 8, 10, 2)
        self.assertEqual(plan.rate, Fraction(8, 5))
        self.assertEqual(plan.starts, ((0, 8), (5, 8)))
        self.assertTrue(replay(plan))

    def test_all_fixed_partitions(self):
        for k, r, b, s, g in itertools.product(range(1, 12), (2, 3), (2, 4), (2, 3), (0, 1, 3)):
            counts, rate = fixed_partition(k, r, b, s, g)
            self.assertEqual(sum(counts), k)
            table = [fastest_period(i, b, s, g) for i in range(1, k+1)]
            rates = [0] + [Fraction(p.requests, p.ticks) for p in table]
            self.assertEqual(rate, max(sum(rates[i] for i in part) for part in compositions(k, r)))
            self.assertLessEqual(rate, fastest_replica_period(k, r, b, s, g).rate)

    def test_three_replicas_can_need_an_irregular_pattern(self):
        plan = fastest_replica_period(9, 3, 2, 2, 1)
        self.assertEqual(plan.rate, Fraction(11, 4))
        self.assertGreater(plan.rate, replica_bounds(9, 3, 2, 2, 1).lower)
        self.assertGreater(plan.states, 0)
        self.assertTrue(replay(plan))
        self.assertTrue(check_rate(plan.rate, *unrestricted(9, 3, 2, 2, 1)))
        again = fastest_replica_period(9, 3, 2, 2000, 1000)
        self.assertEqual(again.rate * 1000, plan.rate)
        self.assertEqual(again.states, plan.states)
        self.assertTrue(replay(again))
        with self.assertRaisesRegex(ValueError, "budget"):
            fastest_replica_period(9, 3, 2, 2, 1, state_limit=5)

    def test_invalid_and_large_integer_inputs(self):
        for args in [(0, 2, 1, 3, 1), (1, False, 1, 3, 1), (1, 1, 1, 4, -1)]:
            with self.assertRaises(ValueError):
                fastest_replica_period(*args)
        for k in range(1, 48):
            plan = fastest_replica_period(k, 2, 8, 100003, 30001, state_limit=1)
            self.assertEqual(plan.states, 0)
            self.assertTrue(replay(plan))
