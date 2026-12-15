"""Check the moving calendar against independent schedules and tight bounds."""
import itertools
import unittest
from collections import Counter
from fractions import Fraction

from robosched.core.replica_frontier import certified_replica_bounds, replica_frontier
from robosched.core.replica_schedule import fastest_replica_period, replica_bounds
from test_replica_schedule import check_rate, replay, unrestricted


def saturated(k, r, b, s, g):
    """All integer phases, then the cumulative optimum on that calendar."""
    top = Fraction(0)
    for phases in itertools.combinations_with_replacement(range(s), r):
        if phases[0] != 0:
            break
        slots = Counter(phases)
        recent = (0,) * (s+g-1)
        seen = {}
        total = tick = 0
        while (tick % s, recent) not in seen:
            seen[tick % s, recent] = tick, total
            now = min(slots[tick % s] * b, k - sum(recent))
            recent = (recent + (now,))[1:]
            total += now
            tick += 1
        t, x = seen[tick % s, recent]
        top = max(top, Fraction(total - x, tick - t))
    return top


class FrontierTest(unittest.TestCase):
    def test_every_phase_and_every_residual(self):
        count = 0
        for r, s, g in itertools.product(range(1, 6), range(2, 7), range(1, 6)):
            if not r*g % s:
                continue
            f = replica_frontier(r, s, g, state_limit=12000)
            for extra in (1, 2):
                busy = f.plan(3, extra, keep_busy=True)
                self.assertEqual(busy.rate, saturated(busy.clients, r, 3, s, g))
                self.assertEqual(len(busy.starts)*s, r*busy.ticks)
                self.assertTrue(replay(busy))
                best = f.plan(3, extra)
                self.assertGreaterEqual(best.rate, busy.rate)
                self.assertTrue(replay(best))
                self.assertEqual(best.rate, fastest_replica_period(best.clients, r, 3, s, g,
                                                                  state_limit=12000).rate)
                count += 1
        self.assertGreater(count, 100)

    def test_small_unrestricted(self):
        for r, s, g in [(1, 3, 1), (2, 3, 1), (3, 2, 1), (3, 5, 2), (4, 3, 1)]:
            f = replica_frontier(r, s, g)
            plan = f.plan(2, 1)
            self.assertTrue(check_rate(plan.rate, *unrestricted(plan.clients, r, 2, s, g)))

    def test_deliberately_idle_can_beat_every_phase(self):
        f = replica_frontier(4, 5, 2)
        self.assertEqual(f.switches, (Fraction(2, 7), Fraction(5, 8)))
        p = f.plan(2, 1)
        self.assertEqual(p.rate, Fraction(28, 19))
        self.assertEqual(len(p.starts), 15)
        self.assertTrue(replay(p))
        self.assertLess(len(p.starts) * p.service, p.replicas * p.ticks)
        self.assertEqual(f.plan(2, 1, keep_busy=True).rate, Fraction(22, 15))
        self.assertEqual(f.plan(2, 1, keep_busy=True).rate, saturated(11, 4, 2, 5, 2))
        for point, a, b in zip(f.switches, f.patterns, f.patterns[1:]):
            ratio = a.value(point)
            self.assertEqual(ratio, b.value(point))
            self.assertEqual(f.plan(point.denominator, point.numerator).rate, point.denominator * ratio)
        self.assertEqual(f.plan(10**40, 5*10**39).rate, p.rate * 5*10**39)

    def test_more_than_one_intermediate_pattern(self):
        f = replica_frontier(5, 29, 8)
        self.assertEqual(f.switches, (Fraction(130, 259), Fraction(46, 73), Fraction(169, 235)))
        self.assertEqual([(p.full, p.partial, p.ticks) for p in f.patterns],
                         [(6, 0, 37), (62, 7, 404), (78, 9, 509), (13, 2, 87)])
        for e in (1, 56, 68, 99):
            p = f.plan(100, e)
            self.assertEqual(fastest_replica_period(600+e, 5, 100, 29, 8).rate, p.rate)

    def test_large_timestamps_and_grid_scaling(self):
        a = replica_frontier(4, 2731, 1384, state_limit=200)
        c = replica_frontier(4, 2731000, 1384000, state_limit=200)
        self.assertEqual((a.states, a.decisions), (c.states, c.decisions))
        self.assertEqual(a.switches, c.switches)
        self.assertEqual(a.plan(20, 11).rate, c.plan(20, 11).rate*1000)
        self.assertTrue(replay(a.plan(20, 11)))

    def test_certified_grid(self):
        for r, s, g in [(3, 7, 4), (4, 101, 41), (5, 29, 8), (3, 700003, 300002)]:
            for extra in (1, 3, 6, 7):
                args = (r*(s+g)//s*8 + extra, r, 8, s, g)
                exact = fastest_replica_period(*args)
                original = replica_bounds(*args)
                for p in (1, 10, 37, 101):
                    z = certified_replica_bounds(*args, p)
                    self.assertTrue(original.lower <= z.lower <= exact.rate <= z.upper <= original.upper)
                    self.assertLessEqual(z.upper * p, z.lower * (p+1))
        args = (5000001, 1000000, 4, 4000000, 1000001)
        self.assertEqual(certified_replica_bounds(*args, 1000, state_limit=1), replica_bounds(*args))

    def test_rejections(self):
        for args in [(4, 2, 1), (3, 1, 0), (True, 1, 2)]:
            with self.assertRaises(ValueError):
                replica_frontier(*args)
        for size in [False, 0, 3]:
            with self.assertRaises(ValueError):
                replica_frontier(4, 5, 2, state_limit=size)
        f = replica_frontier(4, 5, 2)
        for b, e in [(1, 0), (1, 1), (2, True), (3.0, 1)]:
            with self.assertRaises(ValueError):
                f.plan(b, e)
        for p in [True, 0, 0.1]:
            with self.assertRaises(ValueError):
                certified_replica_bounds(11, 4, 2, 5, 2, p)
