from __future__ import annotations

from itertools import product
from random import Random
import unittest

from robosched.core.affinity import AffinityQueue
from robosched.core.batch_cost import BatchCurve
from robosched.core.openings import Opening, assign_eligible, opening_limit
from robosched.core.releases import ReleaseGrid
from robosched.core.window import make_window
from test_horizon import example


class TestOpenings(unittest.TestCase):
    def test_flexible_owner_can_move_before_first_lease(self):
        result = assign_eligible([0, 0], [0, 0], [[0, 1], [0]], 3, 2)
        self.assertEqual(result.owners, (1, 0))
        self.assertEqual(result.requests, (3, 3))
        self.assertEqual(result.displaced, 1)
        later = assign_eligible([3, 1], [0, 6], [[0, 1], [1]], 2, 2)
        self.assertEqual(later.owners, (0, 1))
        self.assertEqual(later.requests, (5, 3))

    def test_uniform_restricted_jobs_minimize_every_solo_suffix(self):
        rand = Random(9223)
        for _ in range(240):
            p, d = rand.randint(1, 5), rand.randint(1, 5)
            k, n = rand.randint(1, 4), rand.randint(1, 6)
            load = [rand.randint(0, 5) for _ in range(k)]
            release = [rand.randint(0, 20) for _ in range(k)]
            rights = [rand.sample(range(k), rand.randint(1, k)) for _ in range(n)]

            def dates(assign):
                return sorted(r+j*d for i, r in enumerate(release)
                              for j in range(load[i]+p*assign.count(i)))

            plan = assign_eligible(load, release, rights, p, d)
            self.assertTrue(all(i in ok for i, ok in zip(plan.owners, rights)))
            best = dates(plan.owners)
            self.assertEqual(sum(plan.requests), sum(load)+p*n)
            for assignment in product(*rights):
                self.assertTrue(all(a <= b for a, b in zip(best, dates(assignment))))

    def test_last_partial_round_can_be_claimed_by_a_busy_owner(self):
        self.assertEqual(opening_limit([1], 2, 2, 1, 3, 7), Opening(1, 1, 2))
        self.assertEqual(opening_limit([1], 2, 2, 1, 3, 8), Opening(1, 1, 4))
        self.assertEqual(opening_limit([1, 0], 2, 2, 1, 3, 7), Opening(2, 0, None))
        self.assertEqual(opening_limit([], 6, 3, 2, 2, 9).latest, -26)
        self.assertIsNone(opening_limit([0]*6, 6, 3, 2, 2, 9).latest)

    def test_gate_matches_rerouting_with_zero_or_one_opening(self):
        rand = Random(113)
        for _ in range(260):
            p, d, b = (rand.randint(1, 4) for _ in range(3))
            k, n = rand.randint(0, 4), rand.randint(1, 4)
            x = [rand.randint(0, 6) for _ in range(k)]
            other = [rand.randint(0, 6) for _ in range(rand.randint(0, 3))]
            t = ReleaseGrid(x+other+[p]*n, b, d).finish().ticks + rand.randrange(5)
            gate = opening_limit(x, n, p, b, d, t, occupied_tail=other.count(t//d+1))
            limit = -1
            for assign in product(range(k+1), repeat=n):
                fixed = [v+assign.count(i)*p for i, v in enumerate(x)]+other
                grid = ReleaseGrid(fixed, b, d)
                if assign.count(k):
                    case = grid.admit(assign.count(k)*p, t)
                    if case:
                        limit = max(limit, case.latest)
                elif not grid.missed(t):
                    limit = None
                    break
            self.assertEqual(limit, max(-1, gate.latest) if gate.extra else None)

    def test_bad_inputs(self):
        for eligibility in [[[]], [[2]], [[-1]], [[True]]]:
            with self.assertRaises(ValueError):
                assign_eligible([0, 0], [0, 0], eligibility, 1, 1)
        with self.assertRaises(ValueError):
            opening_limit([3, 3], 1, 1, 1, 3, 7)
        with self.assertRaises(ValueError):
            opening_limit([], 3, 2, 1, 3, 4)
        with self.assertRaises(ValueError):
            opening_limit([], 1, 2, 1, 3, 7, occupied_tail=2)
        self.assertIsNone(make_window(None, 1, 0., 0., {}, {}, None, [], {}, set()))
        curve = BatchCurve(1, 1, 1.0, 0.5, 1.)
        self.assertIsNone(make_window(curve, 2, 0., 0., {"a"}, {}, None, [2], {}, set()))

    def test_dynamic_activation_boundary(self):
        profile = BatchCurve(1, 1, 1., 1., 1.)
        pending = {"a": 1, "other": 12}
        window = make_window(profile, 4, 0, 0, pending, {"a": [2]}, pending.get, [1, 1],
                             {"a": 2, "other": 1}, set())
        self.assertEqual(window.ticks, 16)
        self.assertEqual(window.limit("a").extra, 0)
        self.assertEqual(window.decision("a", 0, 0, False)[0], 3)
        limit = window.limit("other")
        self.assertLess(limit.latest, 0)
        self.assertEqual(window.decision("other", 3, 3, False)[0], 0)
        window.assign("other")
        self.assertGreater(window.limit("other").latest, limit.latest)
        self.assertEqual(window.total, 16)

    def test_runtime_dispatch_and_recovery(self):
        for lanes in (1, 2):
            for k in (2, 7, 13):
                rand = Random(4993)
                q, node, est = example("abcde"*17, concurrency=k, replicas=lanes,
                                        a=12, b=220, c=140, d=7, e=79)
                q = AffinityQueue(q.items, tail="openings")
                q.load(list(q.items))
                curve = q.controller.batches["n"]
                curve.shape = (4, 8)
                curve.samples.append((0.2, 0.21, 0.4))
                q.controller.history["n"].switches.append(1.4)
                used, events = set(), []
                for step in range(200):
                    q.reserve("n", k, k, "default", node=node, estimator=est,
                              now=step, emit=events.append)
                    if not q.routes:
                        self.assertFalse(q.pending)
                        break
                    self.assertEqual(len(set(q.routes.values())), len(q.routes))
                    iid = rand.choice(list(q.routes))
                    if step in (3, 14):
                        q.reclaim([iid])
                    else:
                        self.assertNotIn(iid, used)
                        used.add(iid)
                        q.complete(iid)
                self.assertEqual(used, set(q.items))
                self.assertTrue(all(("opening" in r) == (lanes == 1) for r in events))
                for event in events:
                    if lanes == 1:
                        data = event["opening"]
                        self.assertEqual(data["jobs"], event["pending"])
                        self.assertEqual(data["capacity"], event["owner_slots"])


if __name__ == "__main__":
    unittest.main()
