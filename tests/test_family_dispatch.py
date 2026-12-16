from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from random import Random

from robosched.cli.analyze import affinity_profile
from robosched.core.affinity import AffinityQueue
from robosched.core.batch_cost import BatchCurve
from robosched.core.estimator import CostEstimator
from robosched.core.family_dispatch import project_families
from robosched.core.family_setup import Family, fastest_setups
from robosched.core.types import NodeState, WorkItemSpec


def fixture(rows, width, rule):
    jobs = [WorkItemSpec(i, str(i), group, {}, max_steps=limit).to_dict()
            for i, (group, limit) in enumerate(rows)]
    q = AffinityQueue({job["item_id"]: job for job in jobs}, tail=rule)
    q.load(q.items)
    node = NodeState("n", "0", width, 1)
    est = CostEstimator()
    est.init_node(node)
    return q, node, est


class TestFamilyDispatch(unittest.TestCase):
    def test_coalesced_joint_wait_and_lease_diagnostics(self):
        q, n, e = fixture([("t", 16)]*2, 2, "family")
        q.controller.batches["n"].observe(dict(metadata=dict(robosched_service=dict(
            queries=3, width=2, stride=8, service_s=.1, sim_s=.3, batch_equivalents=3))), 1)
        events = []

        def pull():
            return q.reserve("n", 2, 1, "default", node=n, estimator=e, emit=events.append)

        original = pull()[0][1]
        q.controller.history["n"].switches.append(10.0)
        n.inflight_progress[original] = (15, 16)
        self.assertEqual(pull(), [])
        self.assertEqual(pull(), [])
        self.assertEqual([x["choice"] for x in events], ["cold", "wait"])
        q.complete(original)
        n.inflight_progress.clear()
        self.assertEqual(pull()[0][2], "hit")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "timeline.jsonl").write_text("\n".join(
                json.dumps(dict(type="affinity_decision", **row)) for row in events))
            lines = affinity_profile(path)
            self.assertIn("wait_events=1", lines[0])
            self.assertIn("Lease forecasts=2", lines[1])
            self.assertIn("Joint plans=3  new copies=1", lines[2])

    def test_avoid_postponing_the_long_replicas_until_too_late(self):
        rows = [(f"task{i}", limit) for i, limit in enumerate([520]*10 + [300, 220, 280]*10)
                for _ in range(2)]
        for rule, expected in [("capacity", 10), ("family", 20), ("priced", 20)]:
            q, n, e = fixture(rows, 24, rule)
            assigned = q.reserve("n", 24, 24, "default", node=n, estimator=e)
            self.assertEqual(len(assigned), 24)
            self.assertEqual(sum(rows[int(i)][1] == 520 for _, i, _ in assigned), expected)

    def test_nonlocal_value_of_two_dedicated_openings(self):
        curve = BatchCurve(2, 8, .1, .05, 1)
        groups = {"a", "b"}
        new, stats = project_families(
            curve, groups, {"a": [1], "b": [1]}, {i: set() for i in range(2)},
            {k: {} for k in groups}, lambda k: 3, dict(a=32, b=32), 0, .1)
        self.assertEqual(stats["ticks"], 16)
        self.assertEqual(Counter(k for _, k, _ in new), Counter(a=1, b=1))
        self.assertFalse(any(hit for _, _, hit in new))

    def test_mixed_owners_and_fallback(self):
        curve = BatchCurve(2, 8, .1, .05, 1)
        groups = {"a", "b"}
        def predict(supply, idle, copies=1):
            return project_families(
                supply, groups, {"b": [2], "c": [4]}, idle,
                {k: dict(expected_results=copies) for k in groups},
                lambda k: 2, dict(a=32, b=32), 0, .1)

        self.assertIsNone(predict(None, {1: set()}))
        self.assertIsNone(predict(curve, {}, 1))
        self.assertIsNone(predict(curve, {2: {"b"}}))
        self.assertIsNone(predict(curve, {3: {"a"}}, 2))
        leases, info = predict(curve, {1: {"a"}, 2: {"a", "b"}})
        self.assertEqual(info["budget"], 0)
        self.assertIn((1, "a", True), leases)
        self.assertEqual(len(leases), len(set(i for i, _, _ in leases)))

    def test_online_plans_drain_under_losses_and_replay(self):
        rng = Random(761)
        certificates = 0
        for width in (1, 3, 8, 24):
            rows = [(f"t{j % 5}", 8 * (1 + j % 5)) for j in range(76)]
            q, n, e = fixture(rows, width, "family")
            q.controller.batches["n"].observe(dict(metadata=dict(robosched_service=dict(
                queries=8, width=4, stride=8, service_s=.1, sim_s=.4, batch_equivalents=2))), 3)
            q.controller.history["n"].switches.append(.25)
            original = deepcopy(q.items)
            done = set()
            for tick in range(180):
                events = []
                count = rng.randrange(1, width+1)
                assigned = q.reserve("n", width, count, "default", node=n, estimator=e, emit=events.append)
                self.assertEqual(len(assigned), sum(e["choice"] != "wait" for e in events))
                self.assertLessEqual(len(assigned), count)
                self.assertEqual(len(q.routes), len(set(q.routes.values())))
                if assigned and "family_plan" in events[0]:
                    certificates += 1
                    proof = events[0]["family_plan"]
                    plan = fastest_setups([Family(x, k, p) for _, x, k, p in proof["families"]],
                                          proof["width"], proof["spacing"],
                                          setup=proof["setup"], budget=proof["budget"])
                    self.assertEqual((proof["ticks"], proof["counts"]), (plan.ticks, plan.counts))
                    self.assertEqual(len(assigned), events[0]["family_size"])
                    self.assertEqual(sum(x != "hit" for _, _, x in assigned), plan.copies)
                if not q.routes:
                    self.assertFalse(q.pending)
                    break
                item = rng.choice(list(q.routes))
                self.assertNotIn(item, done)
                if rng.random() < .15:
                    q.reclaim([item])
                else:
                    q.complete(item)
                    done.add(item)
            self.assertEqual(done, set(original))
            self.assertEqual(q.items, original)
        self.assertGreater(certificates, 0)
