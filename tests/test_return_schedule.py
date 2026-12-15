"""Independent exhaustive search. Idling is allowed even when calls could run."""
import math
import random
import unittest
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product

from robosched.core.chain_cost import chain_slots
from robosched.core.return_schedule import fastest_period, plan_returns


def exact(width, service, gap):
    @lru_cache(None)
    def solve(state):
        if not state:
            return 0
        ready = [i for i, (_, delay) in enumerate(state) if not delay]
        best = math.inf
        # For an ordered sequence of batches each start can be shifted
        # left to the last required release or the previous completion.
        later = [d for _, d in state if d]
        if later:
            wait = min(later)
            best = wait + solve(tuple(sorted((n, max(0, d - wait)) for n, d in state)))
        seen = set()
        for count in range(1, min(width, len(ready)) + 1):
            for chosen in combinations(ready, count):
                new = tuple(sorted((n - int(i in chosen), gap if i in chosen else max(0, d - service))
                                   for i, (n, d) in enumerate(state) if n > 1 or i not in chosen))
                if new not in seen:
                    best = min(best, service + solve(new))
                    seen.add(new)
        return best
    return solve


class ReturnScheduleTest(unittest.TestCase):
    def check(self, plan):
        starts = [0] * len(plan.demand)
        counts = [0] * len(plan.demand)
        end = 0
        for when, clients in plan.batches():
            self.assertLessEqual(end, when)
            self.assertTrue(0 < len(clients) <= plan.width)
            end = when + plan.service
            for i in clients:
                self.assertLessEqual(starts[i], when)
                counts[i] += 1
                starts[i] = end + plan.gap
        self.assertEqual(tuple(counts), plan.demand)
        self.assertEqual(end, plan.ticks)

    def test_noninteger_spacing_and_heterogeneous_chains(self):
        cases = 0
        for width, service in product(range(1, 5), range(1, 6)):
            for gap in range(3*service + 1):
                if math.gcd(service, gap) != 1:
                    continue
                solve = exact(width, service, gap)
                for n in range(7):
                    for demands in combinations_with_replacement(range(1, 5), n):
                        plan = plan_returns(demands, width, service, gap)
                        self.check(plan)
                        optimum = solve(tuple((q, 0) for q in demands))
                        self.assertEqual(plan.ticks, optimum, plan)
                        cases += 1
                solve.cache_clear()
        self.assertEqual(cases, 26040)

    def test_large_cases_integral_reduction_and_witness(self):
        rng = random.Random(731)
        for i in range(100):
            calls = [rng.randint(1, 48) for _ in range(rng.randint(1, 48))]
            width, service, gap = rng.randint(1, 12), rng.randint(1, 50), rng.randint(0, 111)
            self.check(plan_returns(calls, width, service, gap))
            d = rng.randint(1, 8)
            plan = plan_returns(calls, width, service, (d - 1) * service)
            self.assertEqual(plan.ticks, service * chain_slots(calls, width, d))
            self.check(plan)

    def test_idle_or_serve_and_rotating_clients(self):
        # S=10, G=2. With 12 worlds one well-filled batch every 12
        # ticks wins. With 14 worlds two consecutive batches win.
        self.assertEqual(fastest_period(12, 8, 10, 2).pause, 2)
        self.assertEqual(fastest_period(14, 8, 10, 2).pause, 0)
        for k, b, g in product(range(1, 24), [1, 3, 8], [0, 2, 10, 15, 24]):
            s = 10
            period = fastest_period(k, b, s, g)
            due = [0] * k
            for cycle in range(k):
                for j in range(period.requests):
                    step = cycle * period.ticks + j // b * s
                    slot = (cycle * period.requests + j) % k
                    self.assertGreaterEqual(step, due[slot])
                    due[slot] = step + s + g
            # Repeating a finite optimum with at most one extra gap must
            # also respect the steady throughput bound.
            opt = plan_returns([period.requests] * k, b, s, g).ticks
            self.assertLessEqual(opt, k * period.ticks)
            self.assertGreaterEqual(opt + g, k * period.ticks)

    def test_invalid_units(self):
        for bad in (0, -2, True, 0.5, float("inf")):
            for args in (([bad], 2, 3, 0), ([2], bad, 3, 0), ([2], 1, bad, 0)):
                with self.assertRaises(ValueError):
                    plan_returns(*args)
            with self.assertRaises(ValueError):
                fastest_period(bad, 2, 3, 1)
        for gap in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                plan_returns([], 2, 1, gap)
