"""Analytic, adversarial and end-to-end checks for the opt-in scheduling path."""

import json
import random
import tempfile
import threading
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from robosched.backends.base import PythonFuncBackend
from robosched.backends.libero_boot import report_progress
from robosched.backends.replica_start import startup_pool, startup_width
from robosched.core.adaptive import Calibration, Job, project, select_option
from robosched.core.affinity import AffinityQueue
from robosched.core.estimator import CostEstimator
from robosched.core.types import WorkItemSpec
from robosched.runtime.coordinator import CoordinatorState


def make_queue(n, tasks):
    table = {
        str(i): WorkItemSpec(i, str(i), str(i % tasks), {}).to_dict() for i in range(n)
    }
    q = AffinityQueue(table, tail="adaptive")
    q.load(table)
    return q


class ProjectionTest(unittest.TestCase):
    def test_closed_form_including_zero_and_unit_contention(self):
        jobs = {i: Job(("a",), 0, float(v)) for i, v in enumerate([20, 6, 3, 3, 8])}
        for pressure in (0, 0.4, 1):
            span, builds = project(jobs, {}, {}, list(jobs), 1, pressure, 1)
            self.assertAlmostEqual(span, (1 - pressure) * 20 + 40 * pressure)
            self.assertEqual(builds, 0)
        self.assertEqual(jobs[0].work, 20)

    def test_setup_never_competes_with_rollout(self):
        jobs = {0: Job(("a",), 0, 10), 1: Job(("a",), 3, 10)}
        for replicas, pressure, expected in [(1, 1, 20), (1, 0.5, 16.5), (2, 1, 13)]:
            span, _ = project(jobs, {}, {}, [0, 1], replicas, pressure, 0)
            self.assertAlmostEqual(span, expected)

    def decide(self, remaining, build=2, pressure=0, replicas=1, width=2):
        q = make_queue(2, 1)
        cost = CostEstimator(default_task_units=10)
        n = NS(
            node_id="n",
            replicas=replicas,
            leased_items={"0": 0},
            inflight_progress={"0": (10 - remaining, 10)},
        )
        hist = q.controller.history["n"]
        hist.solo.append(1)
        hist.switches.append(build)
        hist.contention.append(pressure)
        q.reserve("n", width, 1, "default")
        events = []
        ret = q.reserve(
            "n", width, width - 1, "default", node=n, estimator=cost, emit=events.append
        )
        self.assertEqual(len(events), 1)
        self.assertEqual(bool(ret), events[0]["choice"] != "wait")
        return events[0]["choice"]

    def test_build_and_progress_can_reverse_decision(self):
        self.assertEqual(self.decide(8), "split")
        self.assertEqual(self.decide(8, build=10), "wait")
        self.assertEqual(self.decide(1), "wait")
        self.assertEqual(self.decide(1, width=6), "wait")

    def test_pressure_and_replica_placement_can_reverse_decision(self):
        self.assertEqual(self.decide(8, pressure=1), "wait")
        self.assertEqual(self.decide(8, pressure=1, replicas=2), "split")

    def test_initial_build_does_not_pollute_switch_cost(self):
        h = Calibration()
        sim = {
            "step_calls": 12,
            "step_s": 1.2,
            "build_s": 5,
            "reset_s": 0.1,
            "set_init_state_s": 0.1,
        }
        result = {
            "worker_id": 2,
            "records": [{"steps": 10}],
            "metadata": {
                "robosched_sim": sim,
                "elapsed_s": 4,
                "inference_wait_s": 2,
                "robosched_service": {"queries": 4, "p10_s": 0.2},
            },
        }
        h.update(result, 9, 2)
        sim["build_s"] = 1
        h.update(result, 5.5, 2)
        self.assertEqual(list(h.initial), [5])
        self.assertEqual(list(h.switches), [1.5])
        self.assertAlmostEqual(h.resets[0], 0.4)
        self.assertAlmostEqual(h.solo[0], 0.24)
        self.assertAlmostEqual(h.contention[0], 0.25)

    def test_random_reclaims_throttling_and_transition_from_large_queue(self):
        rng = random.Random(9)
        q = make_queue(90, 7)
        n = NS(node_id="n", replicas=2, leased_items={}, inflight_progress={})
        hist = q.controller.history["n"]
        hist.solo.append(0.04)
        hist.switches.append(0.6)
        hist.contention.append(0.35)
        cost = CostEstimator(default_task_units=100)
        finished = set()
        for now in range(200):
            if not q.pending and not q.routes:
                break
            rows = q.reserve(
                "n", 7, rng.randint(1, 7), "default", node=n, estimator=cost, now=now
            )
            for _, iid, _ in rows:
                self.assertNotIn(iid, finished)
                n.leased_items[iid] = now
            self.assertTrue(q.routes)
            self.assertEqual(len(set(q.routes.values())), len(q.routes))
            self.assertEqual(set(n.leased_items), set(q.routes))
            iid = rng.choice(list(q.routes))
            if rng.random() < 0.2:
                q.reclaim([iid])
            else:
                q.controller.observe(
                    n,
                    {
                        "item_id": iid,
                        "worker_id": q.routes[iid][1],
                        "metadata": {"robosched_sim": "bad"},
                    },
                    1,
                    q.routes,
                )
                q.complete(iid)
                finished.add(iid)
            n.leased_items.pop(iid)
        self.assertEqual(finished, set(q.items))
        self.assertFalse(q.controller.cold)

    def test_pull_is_live_replay_safe_and_committed_before_training(self):
        specs = [WorkItemSpec(i, str(i), str(i % 3), {}) for i in range(9)]
        with tempfile.TemporaryDirectory() as tmp:
            state = CoordinatorState(
                policy="worker_affinity",
                affinity_tail="adaptive",
                items=specs,
                expected_nodes=1,
                backend=PythonFuncBackend(items=specs, runner_fn=lambda: None),
                output_dir=Path(tmp),
                long_poll_s=0,
            )
            try:
                reg = state.register_node(
                    {"node_id": "n", "gpu_device": "0", "concurrency": 2}
                )
                self.assertEqual(reg["affinity_tail"], "adaptive")
                state.mark_ready("n")
                reply = state.pull_work("n", 2, request_id="one")
                self.assertEqual(reply, state.pull_work("n", 2, request_id="one"))
                a, b = reply["items"]
                iid = a["item_id"]
                state.pull_work("n", 1, progress={iid: [8, 300], "other": [100, 300]})
                self.assertEqual(state.nodes["n"].inflight_progress, {iid: (8, 300)})
                result = {k: a[k] for k in ("item_id", "group_id", "worker_id")}
                result.update(
                    records=[
                        {
                            "record_id": iid,
                            "success": True,
                            "steps": 10,
                            "elapsed_s": 0.5,
                        }
                    ]
                )
                body = {"node_id": "n", "result": result}
                with (
                    patch.object(state.wal, "append", side_effect=OSError),
                    self.assertRaises(OSError),
                ):
                    state.report_complete(body)
                self.assertIn(iid, state.affinity.controller.cold)
                state.report_complete(body)
                self.assertNotIn(iid, state.affinity.controller.cold)
                self.assertIn(b["item_id"], state.affinity.routes)
                self.assertNotIn(iid, state.nodes["n"].inflight_progress)
            finally:
                state.close()


class InstrumentationTest(unittest.TestCase):
    def test_progress_is_atomic_and_action_preserving(self):
        @dataclass
        class Result:
            metadata: dict

        class Policy:
            inference_wait_s = 0
            actions = NS(size=0)

            def step(self, observation, task_description, step):
                self.inference_wait_s += 0.25
                return observation

        def run(args, item, runtime, policy):
            for i in range(17):
                self.assertEqual(policy.step(i, "test", i), i)
                value = json.loads(path.read_text())
                self.assertEqual(
                    value, {"item_id": "a", "step": i // 8 * 8, "max_steps": 32}
                )
            return Result({"key": 7})

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            worker = NS(PolicyActionQueue=Policy, run_chunk=run)
            report_progress(worker, path)
            data = worker.run_chunk(
                NS(max_steps=32), NS(item_id="a"), None, worker.PolicyActionQueue()
            )
            self.assertEqual(data.metadata["key"], 7)
            self.assertEqual(
                data.metadata["robosched_service"], {"queries": 17, "p10_s": 0.25}
            )
            self.assertFalse(path.exists())

    @patch("robosched.backends.replica_start.probe_single_gpu")
    def test_memory_gate_and_cleanup(self, probe):
        probe.return_value = None
        self.assertEqual(startup_width("0", 2, 16), 1)
        probe.return_value = NS(free_gib=38, total_gib=48, util_pct=0)
        self.assertEqual(startup_width("0", 2, 16), 1)
        probe.return_value.free_gib = 46
        self.assertEqual(startup_width("0", 2, 16), 2)
        probe.return_value.util_pct = 90
        self.assertEqual(startup_width("0", 2, 16), 1)
        probe.return_value.util_pct = 0
        barrier = threading.Barrier(2, timeout=3)
        completed = []

        class Pool:
            gpu_devices = ("0",)
            adapter = NS(_replica_lock=threading.Lock())
            cuda_mps = None
            processes = ()

            def _launch_replicas(self, contexts, timeout, *, shared_deadline):
                barrier.wait()
                if contexts == [0]:
                    raise ValueError("startup failed")
                completed.extend(contexts)

        with (
            patch.dict("os.environ", {"ROBOSCHED_REPLICA_START_PEAK_GIB": "16"}),
            self.assertRaisesRegex(ValueError, "startup failed"),
        ):
            startup_pool(Pool)()._launch_replicas([0, 1], 60, shared_deadline=True)
        self.assertEqual(completed, [1])


class AnalysisTest(unittest.TestCase):
    def test_forecast_is_local_and_wait_events_are_not_assignments(self):
        from robosched.cli.analyze import affinity_profile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            row = {
                "type": "affinity_decision",
                "choice": "hit",
                "active": 3,
                "live": 2,
                "t_s": 4,
                "predicted_s": 7,
            }
            (path / "timeline.jsonl").write_text(
                json.dumps(row) + "\n" + json.dumps({**row, "choice": "wait"}) + "\n"
            )
            data = {"per_node": {"n": {}}, "makespan_s": 10, "checkpoints": ["a"]}
            (path / "summary.json").write_text(json.dumps(data))
            lines = affinity_profile(path)
            self.assertIn("wait_events=1", lines[0])
            self.assertIn("=2/3", lines[1])
            self.assertIn("MAE=1.000s", lines[2])
            data["per_node"]["m"] = {}
            (path / "summary.json").write_text(json.dumps(data))
            self.assertEqual(len(affinity_profile(path)), 2)


class SplitBoundaryTest(unittest.TestCase):
    def test_machine_roundoff_never_defers_an_equivalent_lease(self):
        # Adjusted seconds from two real 40-episode runs on different hosts.
        for split, wait in [
            (26.122749024827332, 26.12274902482733),
            (15.741577784518629, 15.741577784518627),
        ]:
            self.assertEqual(
                select_option([(split, "split"), (wait, "wait")], lambda x: x[0])[1],
                "split",
            )
            self.assertEqual(
                select_option(
                    [(split, "split"), (wait - 0.01, "wait")], lambda x: x[0]
                )[1],
                "wait",
            )

    def test_two_worker_formula_includes_overlap_of_reset(self):
        rng = random.Random(1410)
        key = ("ck", "suite", "group")
        for _ in range(300):
            r, setup, reset, work = (rng.uniform(0.001, 30) for _ in range(4))
            pressure = rng.random()
            owner = {0: Job(key, 0, r)}
            both = {**owner, 1: Job(key, setup + reset, work)}
            split, _ = project(both, {}, {}, [0, 1], 1, pressure, setup)
            wait, _ = project(
                owner, {key: [(reset, work)]}, {}, [0, 1], 1, pressure, setup, hold=(1,)
            )
            gain = min(r - setup, reset) + (1 - pressure) * min(
                max(0, r - setup - reset), work
            )
            self.assertAlmostEqual(wait, r + reset + work)
            self.assertAlmostEqual(wait - split, gain)
