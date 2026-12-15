"""Compare rank cuts with exhaustive allocations and idling in a small service calendar."""
from functools import lru_cache
from itertools import combinations, product
import random
import unittest

from robosched.core.calendar import Opportunity, assign_calendar
from robosched.core.slot_work import (least_workers, load_floor, pack_slots, slot_capacity,
                                       slot_ranks, uniform_capacity)


def all_placements(jobs, k):
    loads = {(0,)*k}
    for q in jobs:
        loads = {tuple(sorted([x+q*(j == i) for j, x in enumerate(row)], reverse=True))
                 for row in loads for i in range(k)}
    return loads


def search(slots):
    @lru_cache(None)
    def solve(i, state):
        if i == len(slots):
            return 0
        t = slots[i]
        eligible = [j for j, (q, r) in enumerate(state) if q and r <= t.start]
        best = 0
        for b in range(1+min(t.width, len(eligible))):
            for group in combinations(eligible, b):
                new = tuple(sorted((q-1, t.reusable) if j in group else (q, r)
                                   for j, (q, r) in enumerate(state)))
                best = max(best, b+solve(i+1, new))
        return best

    return lambda q: solve(0, tuple(sorted((n, 0) for n in q)))


class SlotWorkTests(unittest.TestCase):
    def test_ranks_and_equal_jobs(self):
        slots = [Opportunity(i, 2, i+2) for i in range(9)]
        r = slot_ranks(slots, 6)
        self.assertEqual(r, (0, 5, 10, 14, 18, 18, 18))
        self.assertEqual(least_workers(6, 3, r), 6)
        self.assertIsNone(least_workers(6, 3, r[:6]))
        self.assertEqual(uniform_capacity(6, 3, r[:5]).missed, 2)
        self.assertEqual(uniform_capacity(6, 3, r[:5]).bottleneck, 2)
        self.assertEqual(least_workers(2, 4, r), 2)

    def test_arbitrary_calendars_and_packings(self):
        rng = random.Random(41017)
        for k in range(1, 5):
            for _ in range(12):
                times = sorted(rng.choices(range(7), k=5))
                slots = []
                end = 0
                for t in times:
                    end = max(end, t+rng.randint(1, 5))
                    slots.append(Opportunity(t, rng.randint(1, 3), end))
                opt = search(slots)
                ranks = slot_ranks(slots, k)
                for j in range(1, k+1):
                    self.assertEqual(opt([len(slots)]*j), ranks[j])
                for n in range(1, 7):
                    for q in [[2]*n, [rng.randint(1, 5) for _ in range(n)]]:
                        plan = pack_slots(q, k)
                        self.assertEqual(sorted(sum(plan.jobs, ())), list(range(n)))
                        floor = load_floor(q, k)
                        best = 0
                        for loads in all_placements(q, k):
                            for i in range(k+1):
                                self.assertGreaterEqual(sum(loads[:i]), floor[i])
                            exact = opt(loads)
                            self.assertEqual(exact, slot_capacity(loads, ranks).requests)
                            best = max(exact, best)
                        low, high = plan.interval(ranks)
                        self.assertLessEqual(low.requests, best)
                        self.assertLessEqual(best, high.requests)
                        self.assertLessEqual(high.requests-low.requests, plan.max_loss)
                        self.assertEqual(low.requests, assign_calendar(plan.loads, slots).completed_requests)
                        if min(q) == max(q):
                            self.assertEqual(uniform_capacity(n, q[0], ranks).requests, best)
                            self.assertEqual(plan.max_loss, 0)

    def test_reservation_can_help_even_when_all_jobs_are_equal(self):
        # Choosing by the current job alone can get the last two jobs started too late.
        calendar = [Opportunity(t, 1, t+2) for t in range(12)]
        plan = pack_slots([3]*4, 3)
        self.assertEqual(plan.loads, (6, 3, 3))
        self.assertEqual(plan.interval(slot_ranks(calendar, 3))[0].missed, 0)

    def test_a_placement_certificate_can_be_strict(self):
        jobs = [3, 3, 2, 2, 2]
        plan = pack_slots(jobs, 2)
        self.assertEqual(plan.loads, (7, 5))
        r = slot_ranks([Opportunity(i, 2, i+1) for i in range(6)], 2)
        self.assertEqual(plan.max_loss, 1)
        self.assertEqual(plan.interval(r)[0].requests, 11)
        self.assertEqual(slot_capacity([6, 6], r).requests, 12)

    def test_guardrails(self):
        for x in ([], [1, 2], [0, 1, 3], [0, 2, 0], [0, True]):
            with self.assertRaises(ValueError):
                uniform_capacity(2, 1, x)
        with self.assertRaises(ValueError):
            slot_ranks([Opportunity(0, 2, 4), Opportunity(1, 2, 3)], 2)
        with self.assertRaises(ValueError):
            slot_capacity([2, 3], [0, 3])
        for q, k in product(([], [0], [2.0], [True]), (0, 1)):
            with self.assertRaises(ValueError):
                pack_slots(q, k)

