"""Joint service capacity, setup and remaining duration regression tests."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from robosched.backends.persistent_cmd import PersistentCommandBackend
from robosched.core.adaptive import Job, project
from robosched.core.affinity import AffinityQueue
from robosched.core.batch_cost import BatchCurve, BatchHistory
from robosched.core.estimator import CostEstimator
from robosched.core.types import WorkItemSpec


def sample(**kw):
    data = {
        "queries": 8,
        "width": 8,
        "stride": 8,
        "service_s": 0.16,
        "batch_equivalents": 2.0,
        "sim_s": 2.56,
    }
    data.update(kw)
    return {"metadata": {"robosched_service": data}}


class BatchProjection(unittest.TestCase):
    def test_shares_recover_the_number_of_calls(self):
        inv = [sum(1 / b for _ in range(b)) for b in [1, 4, 3, 8]]
        self.assertAlmostEqual(sum(inv), 4)
        h = BatchHistory()
        h.observe(sample(), 6)
        c = h.curve()
        self.assertAlmostEqual(c.step_s, 0.06)
        self.assertAlmostEqual(c.coarrival, 0.5)
        self.assertEqual(c.width(7), 4)
        self.assertEqual(c.width(100), 8)
        self.assertEqual(c.factor(1), 1)
        self.assertGreater(c.factor(32), 1)

    def test_unusable_telemetry_and_shape_change(self):
        h = BatchHistory()
        for data in [
            {"service_s": float("nan")},
            {"batch_equivalents": 9.0},
            {"width": 0},
            {"queries": 0},
            {"sim_s": -1},
        ]:
            h.observe(sample(**data), 4)
        self.assertIsNone(h.curve())
        for _ in range(50):
            h.observe(sample(), 4)
        self.assertEqual(len(h.samples), 32)
        h.observe(sample(width=2, batch_equivalents=4.0), 2)
        self.assertEqual(len(h.samples), 1)
        self.assertEqual(h.curve().capacity, 2)

    def test_parallel_lane_and_padding_limits(self):
        jobs = {i: Job(("g",), 0, 3.0) for i in range(4)}
        for cap, peers, replicas, expected, waste in [
            (1, 1, 1, 12, 0),
            (4, 1, 1, 3, 0),
            (4, 0, 1, 12, 9),
            (4, 1, 2, 3, 3),
        ]:
            charges = {}
            makespan, builds = project(
                jobs,
                {},
                {},
                tuple(jobs),
                replicas,
                0,
                0,
                curve=BatchCurve(cap, 1, 1, 0, peers),
                accounting=charges,
            )
            self.assertEqual((makespan, builds), (expected, 0))
            self.assertAlmostEqual(charges["padded_lane_s"], waste)

    def test_cold_start_and_lost_worker_fall_back_to_split(self):
        items = {
            str(i): WorkItemSpec(i, str(i), str(i % 3), {}).to_dict() for i in range(9)
        }
        q = AffinityQueue(items, tail="joint")
        q.load(items)
        node = NS(node_id="n", replicas=1)
        pairs = q.reserve("n", 3, 3, "default", node=node, estimator=CostEstimator())
        self.assertEqual([x[2] for x in pairs], ["cold"] * 3)
        self.assertEqual(len(q.controller.cold), 3)
        q.controller.batches["n"].observe(sample(), 2)
        q.reclaim([x[1] for x in pairs])
        q.forget_node("n")
        self.assertFalse(q.controller.cold)
        self.assertNotIn("n", q.controller.batches)
        self.assertEqual(sum(map(len, q.pending.values())), 9)

    def decision(self, cap, build):
        items = {str(i): WorkItemSpec(i, str(i), "x", {}).to_dict() for i in range(2)}
        q = AffinityQueue(items, tail="joint")
        q.load(items)
        node = NS(
            node_id="n",
            replicas=1,
            leased_items={"0": 0},
            inflight_progress={"0": (2, 10)},
        )
        q.reserve("n", 2, 1, "default")
        q.controller.batches["n"].observe(
            sample(
                width=cap, service_s=1.0, sim_s=0, stride=1, batch_equivalents=8 / cap
            ),
            1,
        )
        q.controller.history["n"].solo.append(1.0)
        q.controller.history["n"].switches.append(build)
        events = []
        q.reserve(
            "n",
            2,
            1,
            "default",
            node=node,
            estimator=CostEstimator(default_task_units=10),
            emit=events.append,
        )
        self.assertEqual(events[0]["batch_curve"]["capacity"], cap)
        self.assertTrue(all("padded_lane_s" in opt for opt in events[0]["options"]))
        return events[0]["choice"]

    def test_same_backlog_reverses_with_capacity_or_setup(self):
        self.assertEqual(self.decision(1, 1), "wait")
        self.assertEqual(self.decision(2, 1), "split")
        self.assertEqual(self.decision(2, 30), "wait")


class RuntimeTests(unittest.TestCase):
    def test_shutdown_closes_each_slot_concurrently(self):
        stop = threading.Barrier(3)
        done = []

        def close():
            stop.wait(timeout=3)
            done.append(True)

        backend = PersistentCommandBackend(cmd_template="test", items=[])
        backend._slots = {i: NS(stop=close) for i in range(3)}
        with patch.dict(os.environ, ROBOSCHED_PARALLEL_CLOSE="1"):
            backend.teardown_node()
        self.assertEqual(len(done), 3)
        self.assertFalse(backend._slots)

    def test_bad_publish_does_not_hang_or_read_partial_states(self):
        try:
            from examples.libero_sipb.catalog import receive
        except ImportError:
            self.skipTest("Optional simulator dependencies")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "catalog.pending").write_text("partial")
            (root / "failed").touch()
            with self.assertRaisesRegex(RuntimeError, "catalog"):
                receive(root, timeout_s=1)

    def test_read_only_states(self):
        try:
            import numpy as np

            from examples.libero_sipb.catalog import receive
        except ImportError:
            self.skipTest("Optional simulator dependencies")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.save(root / "init0.npy", np.array([[1.0, 2.0]]))
            (root / "catalog.json").write_text(json.dumps([{"name": "task"}]))
            tasks, states = receive(root)
            self.assertEqual(tasks[0].name, "task")
            self.assertEqual(states[0].tolist(), [[1.0, 2.0]])
            with self.assertRaises(ValueError):
                states[0][0, 0] = 0
