"""Independent enumeration of every ready subset, including a possible wait."""
import math
import random
import unittest
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product

from robosched.core.call_frontier import call_frontier, work_budget
from robosched.core.chain_cost import chain_slots
from robosched.core.return_schedule import plan_returns


def exact(width, service, gap):
    @lru_cache(None)
    def solve(state):
        if not state:
            return ((0, 0),)
        ready = [i for i, (_, delay) in enumerate(state) if delay == 0]
        blocked = [delay for _, delay in state if delay]
        options = {}
        if blocked:
            wait = min(blocked)
            nxt = tuple(sorted((q, max(0, delay-wait)) for q, delay in state))
            options.update((n, t+wait) for n, t in solve(nxt))
        seen = set()
        for k in range(1, min(width, len(ready))+1):
            for batch in combinations(ready, k):
                nxt = tuple(sorted((q-int(i in batch), gap if i in batch else max(0, delay-service))
                                   for i, (q, delay) in enumerate(state) if q > 1 or i not in batch))
                if nxt not in seen:
                    for n, t in solve(nxt):
                        options[n+1] = min(options.get(n+1, math.inf), t+service)
                    seen.add(nxt)
        result = []
        for n, t in sorted(options.items()):
            if not result or t < result[-1][1]:
                result.append((n, t))
        return tuple(result)
    return solve


def verify(plan):
    times = [0]*len(plan.demand)
    q = list(plan.demand)
    end = calls = 0
    for t, group in plan.batches():
        if t < end or not 0 < len(group) <= plan.width or len(set(group)) != len(group):
            raise AssertionError((plan, t, group))
        end = t+plan.service
        calls += 1
        for i in group:
            if t < times[i] or q[i] <= 0:
                raise AssertionError((plan, t, i, times, q))
            times[i] = end+plan.gap
            q[i] -= 1
    if any(q) or end != plan.ticks or calls != plan.calls:
        raise AssertionError((plan, q, end, calls))


class CallFrontierTest(unittest.TestCase):
    def test_ten_worlds(self):
        plans = call_frontier([2]*10, 8, 1, 1)
        self.assertEqual([(p.calls, p.ticks) for p in plans], [(3, 5), (4, 4)])
        for p in plans:
            verify(p)
        quick = work_budget(plans, cores=4, fixed_cpu=0, call_cpu=4)
        limited = work_budget(plans, cores=4, fixed_cpu=2, call_cpu=5)
        self.assertEqual((quick.ticks, quick.plan.calls), (4, 4))
        self.assertEqual((limited.ticks, limited.plan.calls, limited.cpu_ticks), (5, 3, 5))
        self.assertEqual(work_budget(plans, cores=4, fixed_cpu=2, call_cpu=5, outside=2).plan.calls, 4)

    def test_all_ready_subsets(self):
        for b, s, g in product(range(1, 4), range(1, 4), range(8)):
            if math.gcd(s, g) != 1:
                continue
            solve = exact(b, s, g)
            for k in range(6):
                for q in combinations_with_replacement(range(1, 4), k):
                    plans = call_frontier(q, b, s, g)
                    self.assertEqual(tuple((p.calls, p.ticks) for p in plans),
                                     solve(tuple((x, 0) for x in q)), (q, b, s, g))
                    for p in plans:
                        verify(p)

    def test_large_endpoints(self):
        rng = random.Random(48013)
        for _ in range(100):
            q = [rng.randint(1, 32) for _ in range(rng.randint(1, 36))]
            b, s, g = rng.randint(1, 20), rng.randint(1, 10), rng.randint(0, 24)
            plans = call_frontier(q, b, s, g)
            self.assertEqual(plans[0].calls, chain_slots(q, b))
            self.assertEqual(plans[-1].ticks, plan_returns(q, b, s, g).ticks)
            for p in plans:
                verify(p)

    def test_bad_units_and_mixed_scenarios(self):
        x = call_frontier([1, 2], 1, 2, 2)
        y = call_frontier([2, 1], 1, 2, 2)
        for bad in (False, -1, math.inf, 0.75):
            with self.assertRaises(ValueError):
                call_frontier([bad], 1, 1, 0)
            with self.assertRaises(ValueError):
                work_budget(x, cores=1, fixed_cpu=bad, call_cpu=1)
        for plans in ([], x+y):
            with self.assertRaises(ValueError):
                work_budget(plans, cores=1, fixed_cpu=0, call_cpu=1)
        with self.assertRaises(ValueError):
            work_budget(x, cores=0, fixed_cpu=1, call_cpu=1)
