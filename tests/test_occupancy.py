from __future__ import annotations

import math
import unittest

from robosched.core.affinity import AffinityQueue
from robosched.core.estimator import CostEstimator
from robosched.core.occupancy import Occupancy, ReturnSample, missed_starts
from robosched.core.types import NodeState, WorkItemSpec


def timing(**kwargs):
    service = dict(width=2, stride=8, queries=4, missed_starts=3, gap_count=3,
                   batch_equivalents=2, settle_s=0, service_s=0.1)
    service.update(kwargs)
    return dict(robosched_service=service, robosched_sim=dict(build_s=0, reset_s=0))


class OccupancyTest(unittest.TestCase):
    def test_return_at_an_exact_launch_and_just_after(self):
        self.assertEqual(missed_starts(0, .1), 0)
        self.assertEqual(missed_starts(1e-8, .1), 1)
        self.assertEqual(missed_starts(.1, .1), 1)
        self.assertEqual(missed_starts(math.nextafter(.1, 1), .1), 2)
        self.assertEqual(missed_starts(1e6, .01), 64)
        for g, s in ((-1, 1), (0, 0), (1, math.nan), (math.inf, 1)):
            with self.assertRaises(ValueError):
                missed_starts(g, s)

    def test_optional_return_samples_are_validated(self):
        self.assertIsNotNone(ReturnSample.parse(timing()))
        for sample in (None, {}, "no", timing(missed_starts=-1), timing(missed_starts=193),
                       timing(gap_count=3.0), timing(width=True), timing(service_s=0),
                       timing(settle_s=math.inf), timing(batch_equivalents=math.nan),
                       timing(batch_equivalents=1.9), timing(queries=1, gap_count=0),
                       timing(service_s=10**1000), timing(width=[])):
            self.assertIsNone(ReturnSample.parse(sample))

    def test_estimates_and_feedback_scope(self):
        pop = Occupancy()
        for _ in range(3):
            pop.observe(timing(), "c")
        self.assertEqual(pop.target("c", 8, 40)["admission_source"], "ceiling")
        pop.observe(timing(), "c")
        self.assertEqual(pop.target("c", 8, 40)["admit"], 4)
        self.assertEqual(pop.target("d", 8, 40)["admit"], 8)
        self.assertEqual(pop.target("c", 8, 8)["admission_source"], "drain")
        for _ in range(32):
            pop.observe(timing(settle_s=.2), "c")
        self.assertEqual(pop.target("c", 8, 40)["admit"], 5)
        for _ in range(8):
            pop.observe(timing(batch_equivalents=4), "c")
        self.assertEqual(pop.target("c", 8, 40)["admission_source"], "underfill")
        pop.observe(timing(stride=3), "c")
        self.assertEqual(len(pop.recent), 1)
        pop.observe(timing(), "d")
        self.assertEqual(len(pop.recent), 1)

    def test_caps_only_new_assignments_then_drains_with_no_missing_rows(self):
        items = {str(i): WorkItemSpec(i, str(i), "task", {}, suite_id="s").to_dict()
                 for i in range(29)}
        q = AffinityQueue(items, tail="occupancy")
        q.load(items)
        n, estimator = NodeState("n", "0", 8, 1), CostEstimator()
        estimator.init_node(n)
        rows, finished = [], set()

        def reserve():
            return q.reserve("n", 8, 8, "default", node=n, estimator=estimator, emit=rows.append)

        def finish(iid):
            self.assertNotIn(iid, finished)
            result = dict(item_id=iid, worker_id=q.routes[iid][1], metadata=timing())
            q.controller.observe(n, result, 2, q.routes)
            q.complete(iid)
            finished.add(iid)

        self.assertEqual(len(reserve()), 8)
        for iid in list(q.routes)[:4]:
            finish(iid)
        remaining = q.routes.copy()
        self.assertEqual(reserve(), [])
        self.assertEqual(remaining, q.routes)
        finish(next(iter(q.routes)))
        self.assertEqual(len(reserve()), 1)
        self.assertEqual(rows[-1]["admit"], 4)
        q.reclaim([next(iter(q.routes))])
        while q.pending or q.routes:
            reserve()
            self.assertTrue(q.routes)
            finish(next(iter(q.routes)))
        self.assertEqual(finished, set(items))
        self.assertTrue(any(r["admission_source"] == "drain" for r in rows))
        q.forget_node("n")
        self.assertNotIn("n", q.controller.populations)


if __name__ == "__main__":
    unittest.main()
