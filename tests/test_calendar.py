"""Reference search allows deliberate idling, underfilled batches and all priorities."""
from functools import lru_cache
from itertools import combinations, product
import random
import unittest

from robosched.core.calendar import Opportunity, assign_calendar, lower_envelope


def oracle(q, slots, releases):
    @lru_cache(None)
    def best(k, left, ready):
        if k == len(slots):
            return 0
        s = slots[k]
        eligible = [i for i, (n, t) in enumerate(zip(left, ready)) if n and t <= s.start]
        score = 0
        for w in range(min(s.width, len(eligible))+1):
            for batch in combinations(eligible, w):
                rem = tuple(n - (i in batch) for i, n in enumerate(left))
                back = tuple(s.reusable if i in batch else t for i, t in enumerate(ready))
                score = max(score, w + best(k+1, rem, back))
        return score

    return best(0, tuple(q), tuple(releases))


def verify(q, slots, release, estimates=None, delays=None):
    result = assign_calendar(q, slots, releases=release, forecasts=estimates, delays=delays)
    nominal = lower_envelope(slots)
    opt = oracle(q, nominal, release)
    if not result.completed_requests <= opt <= result.completed_requests + result.prefix_loss_bound:
        raise AssertionError((q, slots, release, estimates, delays, opt, result))
    sent = [0] * len(q)
    back = list(release)
    for s, batch in zip(slots, result.selected, strict=True):
        choices = [i for i, t in enumerate(back) if t <= s.start and sent[i] < q[i]]
        if len(set(batch)) != len(batch) or len(batch) != min(s.width, len(choices)):
            raise AssertionError("Bad batch occupancy")
        for i in batch:
            if i not in choices:
                raise AssertionError("Early or extra request")
            sent[i] += 1
            if sent[i] < q[i]:
                back[i] = s.reusable + (delays[i][sent[i]-1] if delays is not None else 0)
    if tuple(n-c for n, c in zip(q, sent)) != result.unserved:
        raise AssertionError("Wrong accounting")
    return result, opt


class CalendarTest(unittest.TestCase):
    def test_known_lengths_uneven_capacity_and_release(self):
        grids = [
            (Opportunity(0, 1, 3), Opportunity(1, 2, 3), Opportunity(2, 1, 5),
             Opportunity(3, 2, 5), Opportunity(5, 1, 10)),
            (Opportunity(1, 1, 2), Opportunity(1, 1, 3), Opportunity(2, 3, 4),
             Opportunity(3, 2, 4), Opportunity(4, 3, 5)),
        ]
        for slots, q, releases in product(grids, product(range(1, 4), repeat=3),
                                          [(0, 0, 0), (1, 0, 3), (2, 1, 1)]):
            for n in range(1, len(slots)+1):
                result, opt = verify(q, slots[:n], releases)
                self.assertEqual(result.completed_requests, opt)

    def test_unknown_lengths_overtaking_and_variable_delays(self):
        rng = random.Random(408)
        for _ in range(300):
            times = sorted(rng.choices(range(7), k=6))
            slots = [Opportunity(t, rng.randint(1, 2), t+rng.randint(1, 4)) for t in times]
            q = tuple(rng.randint(1, 4) for _ in range(3))
            est = tuple(max(0, n + rng.choice([0, 0, -1, 1])) for n in q)
            delays = [[rng.randint(0, 1) for _ in range(n-1)] for n in q]
            verify(q, slots, [0, 1, 2], est, delays)

    def test_unit_constants_are_sharp(self):
        regular = [Opportunity(t, 1, t+2) for t in range(3)]
        for estimate in [(1, 1), (2, 2)]:
            result, opt = verify((1, 2), regular, [0, 0], estimate)
            self.assertEqual((opt, result.completed_requests, result.forecast_error), (3, 2, 1))
        irregular = [Opportunity(0, 1, 4), Opportunity(1, 1, 2), Opportunity(2, 1, 3)]
        result, opt = verify((1, 2), irregular, [0, 0])
        self.assertEqual((opt, result.completed_requests, result.return_penalty), (3, 2, 1))
        self.assertEqual(oracle((1, 2), irregular, [0, 0]), 3)

    def test_only_the_prediction_ends_at_zero(self):
        result = assign_calendar([4], [Opportunity(i, 1, i+1) for i in range(6)], forecasts=[0])
        self.assertEqual(result.selected, ((0,),)*4 + ((), ()))
        self.assertEqual(result.unserved, (0,))

    def test_invalid_data(self):
        for slots in ([Opportunity(2, 1, 3), Opportunity(1, 1, 3)],
                      [Opportunity(0, True, 1)], [Opportunity(0, 1, 0)]):
            with self.assertRaises(ValueError):
                assign_calendar([1], slots)
        for kwargs in [dict(releases=[]), dict(forecasts=[-1]), dict(delays=[[]]),
                       dict(delays=[[-1]]), dict(delays=[])]:
            with self.assertRaises(ValueError):
                assign_calendar([2], [], **kwargs)
        self.assertEqual(assign_calendar([], []).completed_requests, 0)
