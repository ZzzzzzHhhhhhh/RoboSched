from __future__ import annotations

import itertools
import random
import unittest
from collections import defaultdict

from robosched.core.affinity import AffinityQueue
from robosched.core.estimator import CostEstimator
from robosched.core.horizon import bounded_units, projected_units, warm_capacity
from robosched.core.types import NodeState, WorkItemSpec


def example(names="abc", replicas=1, concurrency=3, **priors):
    items = {str(i): WorkItemSpec(i, str(i), g, {}, suite_id="suite").to_dict()
             for i, g in enumerate(names)}
    queue = AffinityQueue(items, tail="horizon")
    queue.load(list(items))
    node = NodeState("n", "0", concurrency, replicas)
    est = CostEstimator(prior_task_units=priors)
    est.init_node(node)
    return queue, node, est


class HorizonTest(unittest.TestCase):
    def test_future_capacity_is_clocked_from_each_owners_release(self):
        self.assertEqual(warm_capacity(6, 2, [2, 3, 5, 6, 10]), 3)
        self.assertEqual(warm_capacity(.3, .1, [.1]), 2)
        self.assertEqual(warm_capacity(9, 1, []), 0)

    def test_cold_horizons_do_not_override_historical_task_costs(self):
        q, n, e = example("ab", a=91)
        self.assertEqual(bounded_units(e, q.key("0"), [], 120), 91)
        self.assertEqual(bounded_units(e, q.key("0"), [], 40), 40)
        self.assertLess(bounded_units(e, q.key("1"), [], 200), bounded_units(e, q.key("1"), [], 500))
        self.assertLessEqual(bounded_units(e, q.key("1"), [700]*4, 500), 500)
        self.assertFalse(e.all_units)

    def test_capacity_avoids_premature_split_without_idling(self):
        # One long owner has enough time for its second episode while short
        # tasks keep the other worker busy. Remove the backlog and it splits.
        for names, second in [("aa"+"b"*8, "2"), ("aab", "1")]:
            q, n, e = example(names, concurrency=2, a=150, b=70)
            q = AffinityQueue(q.items, tail="capacity")
            q.load(q.items)
            q.controller.history["n"].switches.append(1.0)
            q.controller.history["n"].solo.append(0.1)
            events = []
            pairs = q.reserve("n", 2, 2, "default", node=n, estimator=e, emit=events.append)
            self.assertEqual([p[1] for p in pairs], ["0", second])
            self.assertTrue(all(x["target_s"] > 0 and x["owner_slots"] >= 0 for x in events))

    def test_new_priority_handles_mixed_horizons_and_lease_loss(self):
        q, n, e = example("ab", concurrency=1)
        q.items["0"]["max_steps"] = 220
        q.items["1"]["max_steps"] = 520
        q = AffinityQueue(q.items, tail="capacity")
        q.load(q.items)
        self.assertEqual(q.reserve("n", 1, 1, "default", node=n, estimator=e)[0][1], "1")
        q.reclaim(["1"])
        self.assertFalse(q.controller.cold)
        for iid in ("1", "0"):
            self.assertEqual(q.reserve("n", 1, 1, "default", node=n, estimator=e)[0][1], iid)
            q.complete(iid)
        self.assertFalse(q.pending)

    def test_late_long_chains_brought_forward_even_with_multiple_warm_hints(self):
        q, n, e = example("abc", a=60, b=250, c=90)
        q.sim_cache[("n", 0)] = (("suite", "a"), ("suite", "b"))
        q.resident[("n", 0)] = ("default", "suite", "a")
        rows = []
        self.assertEqual(q.reserve("n", 1, 1, "default", node=n, estimator=e, emit=rows.append),
                         [(0, "1", "hit")])
        self.assertEqual(rows[0]["projected_units"], 250)
        self.assertEqual(rows[0]["build_s"], 0.0)

    def test_real_setup_price_changes_decision(self):
        def pick(build):
            q, n, e = example("ab", a=80, b=140)
            q.controller.history["n"].switches.append(build)
            q.controller.history["n"].solo.append(0.1)
            q.resident[("n", 0)] = ("default", "suite", "a")
            return q.reserve("n", 1, 1, "default", node=n, estimator=e)[0]

        self.assertEqual(pick(9), (0, "0", "hit"))
        self.assertEqual(pick(1), (0, "1", "cold"))

    def test_survivor_is_a_hint_but_never_an_extra_completion(self):
        q, n, e = example("aab", a=80, b=90)
        key = q.key("0")
        self.assertGreater(projected_units(e, key, [235]), projected_units(e, key, []))
        self.assertEqual(len(e.task_unit_samples), 0)
        self.assertEqual(len(e.task_outcomes), 0)

    def test_wait_for_owner_only_when_faster_and_locally_live(self):
        q, n, e = example("aa", a=90)
        h = q.controller.history["n"]
        h.switches.append(1)
        h.solo.append(0.1)
        q.reserve("n", 1, 1, "default", node=n, estimator=e)
        n.leased_items["0"] = 0
        n.inflight_progress["0"] = (299, 300)
        # The duration model is allowed to overestimate. Measure a clear gap.
        h.switches.append(40)
        self.assertEqual(q.reserve("n", 2, 1, "default", node=n, estimator=e), [])
        q.complete("0")
        self.assertEqual(q.reserve("n", 2, 1, "default", node=n, estimator=e), [(0, "1", "hit")])

    def test_calibrated_lane_cost_changes_seconds(self):
        q, n, e = example("ab", a=101, b=50)
        q.controller.batches["n"].observe(dict(metadata=dict(robosched_service=dict(
            queries=8, width=4, stride=8, service_s=0.1, sim_s=0.8, batch_equivalents=2))), 3)
        rows = []
        q.reserve("n", 1, 1, "default", node=n, estimator=e, emit=rows.append)
        self.assertAlmostEqual(rows[0]["predicted_s"], 13 * 0.2)
        self.assertEqual(rows[0]["batch_curve"]["capacity"], 4)

    def test_owner_lost_reclaim_and_checkpoint_change(self):
        q, n, e = example("abbc")
        q.items["3"]["checkpoint_id"] = "next"
        q.load(list(q.items))
        started = q.reserve("n", 3, 3, "default", node=n, estimator=e)
        self.assertEqual(len(started), 3)
        q.reclaim(["0"])
        q.forget_node("n")
        self.assertEqual(q.reserve("n", 3, 1, "default", node=n, estimator=e)[0][1], "0")
        for iid in ("0", "1"):
            q.complete(iid)
        self.assertEqual(q.reserve("n", 3, 1, "default", node=n, estimator=e), [])
        q.complete("2")
        self.assertEqual(q.reserve("n", 3, 1, "default", node=n, estimator=e)[0][1], "3")

    def test_fill_and_drain_preserve_coverage_under_scrambled_completions(self):
        rnd = random.Random(81)
        for width, replicas, rule in itertools.product(
                (1, 4, 12, 65), (1, 2), ("capacity", "horizon", "occupancy")):
            if replicas > width:
                continue
            q, n, e = example(("ccabb"*27), concurrency=width, replicas=replicas, a=82, b=203, c=71)
            q = AffinityQueue(q.items, tail=rule)
            q.load(q.items)
            h = q.controller.history["n"]
            h.switches.append(2.0)
            completed = set()
            slots = defaultdict(list)
            for tick in range(180):
                q.reserve("n", width, rnd.randint(1, width), "default",
                          node=n, estimator=e, now=tick)
                if not q.routes:
                    self.assertFalse(q.pending)
                    break
                self.assertEqual(len(set(q.routes.values())), len(q.routes))
                self.assertFalse(set(q.routes) & completed)
                iid = rnd.choice(list(q.routes))
                slots[q.routes[iid]].append(q.key(iid)[-1])
                q.complete(iid, {"robosched_env_cache_v1": list("abc")})
                completed.add(iid)
            self.assertEqual(completed, set(q.items))
