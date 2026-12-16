"""Placement and timing are checked by two independent enumerations."""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations, product
from random import Random
import unittest

from robosched.core.family_setup import Family, fastest_setups, plan_setups
from robosched.core.releases import ReleaseGrid


def distribute(n, k):
    if k == 0:
        if not n:
            yield ()
    elif k == 1:
        yield (n,)
    else:
        for i in range(n+1):
            for rest in distribute(n-i, k-1):
                yield (i, *rest)


def choices(group, budget, setup):
    # Deduplicate by symmetry only among the newly constructed workers.
    k = len(group.owners)
    for c in range(min(budget, group.jobs)+1):
        for mix in distribute(group.jobs-c, k+c):
            if any(x > y for x, y in zip(mix[k:], mix[k+1:])):
                continue
            loads = tuple(x + y*group.length for x, y in zip(group.owners, mix))
            loads += tuple((1+y)*group.length for y in mix[k:])
            yield c, loads, (0,)*k + (setup,)*c


@lru_cache(maxsize=50000)
def brute(queue, b, d):
    # States carry (time until eligible, remaining work). Include idle steps.
    if not queue:
        return 0
    if queue[0][0] > 0:
        t = queue[0][0]
        return t + brute(tuple((r-t, q) for r, q in queue), b, d)
    free = sum(r == 0 for r, _ in queue)
    best = float("inf")
    for n in range(int(free == len(queue)), min(b, free)+1):
        for take in combinations(range(free), n):
            nxt = tuple(sorted((d-1 if i in take else max(0, r-1), q-int(i in take))
                               for i, (r, q) in enumerate(queue) if q > int(i in take)))
            best = min(best, 1+brute(nxt, b, d))
    return best


def emit(queue, b, d):
    # Independently run the calendar rather than evaluating terminal cuts.
    now = 0
    while queue:
        now = max(now, min(queue)[0])
        focus = sorted(range(len(queue)), key=lambda i: (queue[i][0] > now, -queue[i][1]))
        served = set(i for i in focus[:b] if queue[i][0] <= now)
        queue = [(x if i not in served else now+d, q-int(i in served))
                 for i, (x, q) in enumerate(queue) if q > int(i in served)]
        now += 1
    return now


def enumerate_costs(groups, b, d, setup, budget, timing=brute):
    table = {}
    for parts in product(*(choices(g, budget, setup) for g in groups)):
        c = sum(t[0] for t in parts)
        if c > budget:
            continue
        state = tuple(sorted((r, q) for _, loads, release in parts for r, q in zip(release, loads) if q))
        ticks = timing(state, b, d)
        table[c] = min(ticks, table.get(c, ticks))
    return table


def legal(groups, plan, b, d, setup):
    if len(groups) != len(plan.opened) or len(groups) != len(plan.resident):
        return False
    current, future = [], []
    for old, new, g in zip(plan.resident, plan.opened, groups):
        if (len(old) != len(g.owners) or sum(old)+sum(new) != g.volume
                or any(y < x or (y-x) % g.length for x, y in zip(g.owners, old))
                or any(z <= 0 or z % g.length for z in new)):
            return False
        current.extend(old)
        future.extend(new)
    grid = ReleaseGrid(current+future, b, d, releases=[0]*len(current)+[setup]*len(future))
    return grid.finish().ticks <= plan.ticks


class TestFamilies(unittest.TestCase):
    def test_opportunities_can_be_complementary(self):
        groups = [Family((1,), 3, 4)] * 2
        plans = [fastest_setups(groups, 2, 2, setup=1, budget=i) for i in range(5)]
        self.assertEqual([p.ticks for p in plans], [25, 25, 16, 16, 13])
        self.assertEqual([p.copies for p in plans], [0, 0, 2, 2, 4])
        for n in range(2, 12):
            workload = [Family((0,), n, 3)] * 2
            def solve(k):
                return fastest_setups(workload, 2, n, setup=1, budget=k).ticks
            self.assertEqual(solve(0), (3*n-1)*n+1)
            self.assertEqual(solve(0), solve(1))
            self.assertEqual(solve(2*n-2), 3*n)

    def test_against_all_allocations_and_emission_orders(self):
        rng = Random(387)
        for _ in range(230):
            groups = [Family(tuple(rng.randrange(3) for _ in range(rng.randrange(2))),
                             rng.randrange(3), rng.randrange(1, 4)) for _ in range(2)]
            self.check_case(groups, rng.randrange(1, 4), rng.randrange(1, 4),
                            rng.randrange(6), rng.randrange(4), brute)

    def test_varying_delays_and_lengths(self):
        rng = Random(4760)
        for _ in range(160):
            groups = [Family(tuple(rng.randrange(12) for _ in range(rng.randrange(3))),
                             rng.randrange(4), rng.randrange(1, 6)) for _ in range(3)]
            self.check_case(groups, rng.randrange(1, 5), rng.randrange(1, 7),
                            rng.randrange(15), rng.randrange(4), emit)

    def check_case(self, groups, b, d, setup, budget, timing):
        opt = dict(setup=setup, budget=budget)
        costs = enumerate_costs(groups, b, d, setup, budget, timing)
        fastest = fastest_setups(groups, b, d, **opt)
        if not costs:
            self.assertIsNone(fastest)
            return
        best = min((t, c) for c, t in costs.items())
        self.assertEqual((fastest.ticks, fastest.copies), best, (groups, b, d, opt))
        for ticks in sorted({max(0, t+x) for t in costs.values() for x in (-1, 0, 1)}):
            target = min((n for n, time in costs.items() if time <= ticks), default=None)
            plan = plan_setups(groups, b, d, ticks=ticks, **opt)
            self.assertEqual(target, plan.copies if plan else None, (groups, b, d, opt, ticks))
            if plan:
                self.assertTrue(legal(groups, plan, b, d, setup))

    def test_huge_work_is_compressed(self):
        jobs = 10**16
        plan = fastest_setups([Family((0,), jobs, 10)], 2, 2, setup=0, budget=3)
        self.assertEqual(plan.copies, 3)
        self.assertEqual(plan.ticks, jobs*5)

    def test_empty_demand_and_invalid_values(self):
        self.assertEqual(fastest_setups([], 2, 3, setup=9, budget=1).ticks, 0)
        self.assertIsNone(fastest_setups([Family((), 1, 4)], 2, 3, setup=9, budget=0))
        for values in [([-1], 1, 1), ([0], True, 1), ([], 1, 0), ([], 1.5, 2)]:
            with self.assertRaises(ValueError):
                Family(*values)
        for field in ("setup", "budget", "ticks"):
            with self.assertRaises(ValueError):
                plan_setups([], 2, 1, **(dict(setup=2, budget=0, ticks=1) | {field: -1}))
