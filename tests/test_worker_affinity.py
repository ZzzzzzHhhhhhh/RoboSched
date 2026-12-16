"""Checks for native worker routing, lease identity and fresh-reset semantics."""

from __future__ import annotations

import random
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from robosched.backends.base import PythonFuncBackend
from robosched.backends.libero_boot import reset_like_fresh
from robosched.backends.roboscope import WorkerQueues
from robosched.core.affinity import AffinityQueue
from robosched.core.types import WorkItemSpec
from robosched.runtime.coordinator import CoordinatorState


def items(n=3, r=2):
    return [
        WorkItemSpec(i, str(i), f"task-{i % n}", {"task_id": i % n})
        for i in range(n * r)
    ]


def queue(specs):
    result = AffinityQueue({i.item_id: i.to_dict() for i in specs})
    result.load([i.item_id for i in specs])
    return result


class TestAffinity(unittest.TestCase):
    def test_warm_second_worker_wins_over_first_idle(self):
        q = queue(items(2, 2))
        self.assertEqual(
            q.reserve("n", 2, 2, "default"), [(0, "0", "cold"), (1, "1", "cold")]
        )
        q.complete("1")
        self.assertEqual(q.reserve("n", 2, 2, "default"), [(1, "3", "hit")])
        q.complete("3")
        q.complete("0")
        self.assertEqual(q.reserve("n", 2, 2, "default"), [(0, "2", "hit")])
        self.assertFalse(q.pending)

    def test_match_before_cold_and_honor_throttled_capacity(self):
        q = queue(items(2, 2))
        q.reserve("n", 2, 2, "default")
        q.complete("0")
        q.complete("1")
        q.prune({"2"})
        self.assertEqual(q.reserve("n", 2, 1, "default"), [(1, "3", "hit")])
        self.assertFalse(q.pending)

    def test_spread_before_tail_split(self):
        q = queue(items(2, 3))
        self.assertEqual(
            q.reserve("g", 2, 2, "default"), [(0, "0", "cold"), (1, "1", "cold")]
        )
        self.assertEqual(q.reserve("h", 2, 1, "default"), [(0, "2", "split")])
        with self.assertRaises(ValueError):
            q.validate("g", "2", 0)
        self.assertEqual(q.reserve("h", 2, 1, "default"), [(1, "3", "split")])

    def test_wait_retains_owner_until_drained(self):
        q = queue(items(1, 4))
        q.tail = "wait"
        self.assertEqual(q.reserve("a", 3, 3, "default"), [(0, "0", "cold")])
        self.assertFalse(q.reserve("b", 2, 2, "default"))
        q.complete("0")
        self.assertFalse(q.reserve("b", 2, 2, "default"))
        self.assertEqual(q.reserve("a", 3, 3, "default"), [(0, "1", "hit")])
        q.complete("1")
        q.forget_node("a")
        self.assertEqual(q.reserve("b", 2, 2, "default"), [(0, "2", "cold")])

    def test_wait_has_one_build_per_group(self):
        rng = random.Random(15)
        q = queue(items(10, 7))
        q.tail = "wait"
        events = []
        while q.pending or q.routes:
            for node in ("a", "b"):
                events.extend(q.reserve(node, 4, 4, "default"))
            self.assertTrue(q.routes)
            q.complete(rng.choice(list(q.routes)))
        self.assertEqual(len(events), 70)
        self.assertEqual(sum(reason == "cold" for _, _, reason in events), 10)
        self.assertEqual(sum(reason == "hit" for _, _, reason in events), 60)

    def test_checkpoint_barrier_and_suite_identity(self):
        specs = [
            WorkItemSpec(0, "a", "same", {}, suite_id="a"),
            WorkItemSpec(1, "b", "same", {}, suite_id="b"),
            WorkItemSpec(2, "c", "same", {}, checkpoint_id="other", suite_id="b"),
        ]
        q = queue(specs)
        self.assertEqual(q.reserve("n", 2, 1, "default"), [(0, "a", "cold")])
        q.complete("a")
        self.assertEqual(q.reserve("n", 2, 1, "default"), [(0, "b", "cold")])
        self.assertFalse(q.reserve("n", 2, 1, "default"))
        q.complete("b")
        self.assertEqual(q.reserve("n", 2, 2, "default"), [(0, "c", "cold")])

    def test_random_completions_and_reclaims(self):
        rng = random.Random(71)
        for width in (1, 2, 6):
            specs = items(7, 9)
            q = queue(specs)
            completed = set()
            while q.pending or q.routes:
                for node in ("a", "b"):
                    q.reserve(node, width, rng.randint(1, width + 2), "default")
                self.assertTrue(q.routes)
                self.assertEqual(len(q.routes), len(set(q.routes.values())))
                iid = rng.choice(list(q.routes))
                if rng.random() < 0.25:
                    q.reclaim([iid])
                else:
                    self.assertNotIn(iid, completed)
                    q.complete(iid)
                    completed.add(iid)
            self.assertEqual(completed, {i.item_id for i in specs})

    def test_task_seed_is_reapplied_without_replacing_initial_state(self):
        log = []
        env = SimpleNamespace(
            seed=lambda seed: log.append(seed), reset=lambda: log.append("reset")
        )
        t = SimpleNamespace(env=env, initial_states=["first", "second"])
        w = SimpleNamespace(create_task_runtime=lambda *args, **kw: t)
        reset_like_fresh(w)
        rt = w.create_task_runtime(None, 0, seed=13)
        for _ in range(2):
            rt.env.reset()
        self.assertEqual(log, [13, "reset", 13, "reset"])
        self.assertEqual(rt.initial_states, ["first", "second"])

    def test_reused_hard_reset_has_exactly_one_constructor_pass(self):
        class OpenCloseSampler:
            name, joint_ranges, state_type = "drawer", (0, 1), "open"

        inner = SimpleNamespace(
            parsed_problem={"initial_state": [["open", "drawer"]]},
            object_property_initializers=[OpenCloseSampler()],
            hard_reset=True,
        )
        seen = []

        def reset(retries=0):
            for _ in range(1 + retries):
                inner.object_property_initializers.append(OpenCloseSampler())
                seen.append(len(inner.object_property_initializers))
            return len(seen)

        env = SimpleNamespace(env=inner, seed=lambda _: None, reset=reset)
        w = SimpleNamespace(create_task_runtime=lambda *a: SimpleNamespace(env=env))
        reset_like_fresh(w)
        rt = w.create_task_runtime(None, 0, 3)
        self.assertEqual(rt.env.reset(retries=1), 2)
        self.assertEqual(rt.env.reset(), 3)
        self.assertEqual(seen, [2, 3, 2])
        inner.object_property_initializers[-1].name = "wrong"
        with self.assertRaisesRegex(RuntimeError, "sampler"):
            rt.env.reset()
        self.assertEqual(len(inner.object_property_initializers), 2)
        inner.hard_reset = False
        self.assertEqual(rt.env.reset(), 4)
        self.assertEqual(seen[-1], 3)

    @unittest.skipUnless(find_spec("roboscope_kit"), "requires RoboScope Kit")
    def test_native_queues_isolate_claims_and_drain(self):
        from roboscope_kit.runtime.benchmark.queue import (
            WorkQueue,
            atomic_json,
            item_filename,
        )
        from roboscope_kit.runtime.benchmark.schema import WorkItem

        with tempfile.TemporaryDirectory() as temp:
            lanes = WorkerQueues(Path(temp), 2, WorkQueue)
            lanes.initialize([])
            lanes.start()
            with self.assertRaises(ValueError):
                lanes.for_worker(-1)
            it = WorkItem(1, "id", "g", {}, 1)
            atomic_json(
                lanes.for_worker(1).pending_dir / item_filename(it), it.to_dict()
            )
            self.assertIsNone(lanes.for_worker(0).claim(0))
            self.assertEqual(lanes.for_worker(1).claim(1).item.item_id, "id")
            self.assertFalse(lanes.is_drained())
            lanes.request_stop()
            for slot in lanes.slots:
                self.assertTrue((slot.root / "stop").exists())


def record(assignment):
    return {k: assignment[k] for k in ("item_id", "group_id", "worker_id")} | {
        "records": [
            {
                "record_id": assignment["item_id"],
                "success": True,
                "steps": 2,
                "elapsed_s": 0.3,
            }
        ]
    }


class TestCoordinator(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now = 10.0
        self.specs = items(3, 3)
        self.backend = PythonFuncBackend(items=self.specs, runner_fn=lambda *a: None)

    def start(self, resume=False):
        state = CoordinatorState(
            policy="worker_affinity",
            items=self.specs,
            expected_nodes=1,
            backend=self.backend,
            output_dir=Path(self.tmp.name),
            clock=lambda: self.now,
            lease_timeout_s=3.0,
            long_poll_s=0,
            resume=resume,
        )
        state.register_node({"node_id": "a", "gpu_device": "0", "concurrency": 2})
        state.mark_ready("a")
        return state

    def test_idempotent_reply_invalid_worker_wal_failure_and_resume(self):
        state = self.start()
        try:
            r = state.pull_work("a", 2, request_id="id")
            self.assertEqual(state.pull_work("a", 2, request_id="id"), r)
            a, b = r["items"]
            self.assertNotIn("worker_id", state.items_by_id[a["item_id"]])
            self.assertEqual(state.pull_work("a", 2)["action"], "wait")
            with self.assertRaises(ValueError):
                state.report_complete(
                    {"node_id": "a", "result": dict(record(a), worker_id=1)}
                )
            with (
                patch.object(state.wal, "append", side_effect=OSError("disk")),
                self.assertRaises(OSError),
            ):
                state.report_complete({"node_id": "a", "result": record(a)})
            self.assertEqual(len(state.affinity.routes), 2)
            state.report_complete({"node_id": "a", "result": record(a)})
            state.report_complete({"node_id": "a", "result": record(a)})
            c = state.pull_work("a", 2)["items"][0]
            self.assertEqual(
                (a["worker_id"], a["group_id"]), (c["worker_id"], c["group_id"])
            )
            self.assertNotEqual(c["worker_id"], b["worker_id"])
        finally:
            state.close()
        state = self.start(resume=True)
        try:
            self.assertEqual(set(state.completed_results), {a["item_id"]})
            self.assertFalse(state.affinity.resident)
            while state.phase != "complete":
                work = state.pull_work("a", 2)["items"]
                self.assertTrue(work)
                state.report_many(
                    {"node_id": "a", "results": [record(x) for x in reversed(work)]}
                )
            self.assertEqual(len(state.completed_results), len(self.specs))
        finally:
            state.close()

    def test_expiry_reclaims_without_stale_affinity(self):
        state = self.start()
        try:
            batch = state.pull_work("a", 2)["items"]
            self.now += 5
            self.assertEqual(state.check_lease_expiries(), 2)
            self.assertFalse(state.affinity.routes)
            state.register_node({"node_id": "b", "gpu_device": "1", "concurrency": 2})
            state.mark_ready("b")
            second = state.pull_work("b", 2)["items"]
            self.assertEqual(
                {x["item_id"] for x in second}, {x["item_id"] for x in batch}
            )
            self.assertFalse(
                state.report_complete({"node_id": "a", "result": record(batch[0])})[
                    "ok"
                ]
            )
        finally:
            state.close()


class TestModelTemplate(unittest.TestCase):
    def test_first_model_and_hits_are_pristine(self):
        from robosched.backends.libero_boot import ModelTemplate

        cache = ModelTemplate(lambda xml: {"start": xml}, lambda m: m)
        first = cache("a")
        first["start"] = "dirty"
        second = cache("a")
        self.assertEqual(second, {"start": "a"})
        self.assertIsNot(first, second)
        self.assertEqual(cache.take_counts(), {"mjcf_misses": 1, "mjcf_hits": 1})
        self.assertEqual(cache("b"), {"start": "b"})
        self.assertEqual(cache("a"), {"start": "a"})
        self.assertEqual(cache.take_counts(), {"mjcf_misses": 2, "mjcf_hits": 0})

    def test_recompile_on_cwd_and_fail_closed(self):
        from robosched.backends.libero_boot import ModelTemplate

        def compile_xml(xml):
            if not xml:
                raise ValueError("compile failed")
            return [xml]

        cache = ModelTemplate(compile_xml, list)
        cache("a")
        with patch("os.getcwd", return_value="other"):
            cache("a")
        self.assertEqual(cache.take_counts(), {"mjcf_misses": 2, "mjcf_hits": 0})
        with self.assertRaises(ValueError):
            cache("")
        self.assertIsNone(cache.template)
        self.assertIsNone(cache.key)
        self.assertEqual(cache("a"), ["a"])
        self.assertEqual(cache.take_counts(), {"mjcf_misses": 1, "mjcf_hits": 0})
        with self.assertRaises(RuntimeError):
            ModelTemplate(lambda xml: xml, list)("immutable")

    @unittest.skipUnless(find_spec("mujoco"), "needs optional MuJoCo")
    def test_real_mujoco_c_buffers_are_independent(self):
        import mujoco

        from robosched.backends.libero_boot import ModelTemplate

        xml = '<mujoco><worldbody><geom type="sphere" size="1"/></worldbody></mujoco>'
        cache = ModelTemplate(mujoco.MjModel.from_xml_string, lambda m: m)
        first = cache(xml)
        first.geom_size[0, 0] = 13
        second = cache(xml)
        self.assertEqual(second.geom_size[0, 0], 1)
        second.geom_size[0, 0] = 9
        self.assertEqual(first.geom_size[0, 0], 13)
        self.assertEqual(cache(xml).geom_size[0, 0], 1)


class TestProfileAndBackend(unittest.TestCase):
    def test_counts_separate_items_and_episodes(self):
        import json

        from robosched.cli.analyze import simulator_profile

        def entry(cost, hit):
            return json.dumps(
                {
                    "result": {
                        "records": [{}, {}],
                        "metadata": {
                            "inference_wait_s": 0.3,
                            "robosched_sim": {
                                "build_s": cost,
                                "mjcf_hits": hit,
                                "mjcf_misses": 1 - hit,
                            },
                        },
                    }
                }
            )

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertFalse(simulator_profile(root))
            (root / "completed.jsonl").write_text(
                entry(0.5, 0) + "\n" + entry(0, 1) + "\n{"
            )
            report = simulator_profile(root)
            self.assertIn(
                "items=2 episodes=4 builds=1 items_without_build=1", report[0]
            )
            self.assertIn("policy_wait_s=0.600", report[1])
            self.assertIn("hits=1 compiles=1", report[2])

    def test_require_native_worker_routing(self):
        from robosched.cli.launcher import run_distributed
        from robosched.cli.slurm import generate_slurm_script

        with self.assertRaisesRegex(ValueError, "RoboScope"):
            generate_slurm_script(backend="cmd", policy="worker_affinity")
        self.assertIn("worker_affinity", generate_slurm_script(
            backend="persistent-cmd", policy="worker_affinity"
        ))
        with self.assertRaisesRegex(ValueError, "RoboScope"):
            run_distributed(
                backend="python",
                policy="worker_affinity",
                output_dir=Path("."),
                nodes=[],
            )
        with self.assertRaisesRegex(ValueError, "affinity-tail"):
            run_distributed(
                backend="roboscope",
                policy="central_fifo",
                affinity_tail="wait",
                output_dir=Path("."),
                nodes=[],
            )


class TestTrajectoryGate(unittest.TestCase):
    def test_matched_policy_keys_have_no_arrival_order(self):
        import runpy
        import sys

        fake = SimpleNamespace(GrootN17LiberoBatchedPolicy=object, run=None)
        example = Path(__file__).parents[1] / "examples/groot_libero_paired_policy.py"
        with patch.dict(sys.modules, groot_libero_batched_policy=fake):
            seed = runpy.run_path(str(example))["seed_for"]
        keys = [("a", 0), ("b", 0), ("a", 8)]
        generated = [seed(*x) for x in keys]
        self.assertEqual(len(set(generated)), 3)
        self.assertEqual(generated, list(reversed([seed(*x) for x in keys[::-1]])))

    def test_audit_rejects_missing_digest_mismatch_and_different_protocol(self):
        import hashlib
        import json

        from robosched.cli.pairs import audit_pairs

        def run(folder, inputs, revision="sim-v1"):
            specs = items(1, 1)
            state = CoordinatorState(
                policy="central_fifo",
                items=specs,
                protocol_id=revision,
                output_dir=folder,
                expected_nodes=1,
                backend=PythonFuncBackend(items=specs, runner_fn=lambda *a: None),
            )
            try:
                state.register_node(
                    {"node_id": "n", "gpu_device": "0", "concurrency": 1}
                )
                state.mark_ready("n")
                lease = state.pull_work("n", 1)["items"][0]
                row = record({**lease, "worker_id": 0})
                if inputs:
                    same = hashlib.sha256(b"constant").hexdigest()
                    trace = {
                        "inputs": hashlib.sha256(inputs).hexdigest(),
                        "states": same,
                        "actions": same,
                    }
                    row["metadata"] = {
                        "robosched_trajectory_v1": {row["item_id"]: trace}
                    }
                state.report_complete({"node_id": "n", "result": row})
            finally:
                state.close()
            self.assertTrue(
                json.loads((folder / "summary.json").read_text())["integrity"][
                    "coverage_verified"
                ]
            )

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            run(p / "a", b"rgb")
            run(p / "b", b"rgb")
            run(p / "c", b"drift")
            run(p / "d", None)
            run(p / "e", b"rgb", "sim-v2")
            self.assertTrue(audit_pairs(p / "a", p / "b")["trajectory_verified"])
            for other in ("c", "d", "e"):
                self.assertFalse(audit_pairs(p / "a", p / other)["trajectory_verified"])
            self.assertFalse(audit_pairs(p / "d", p / "d")["trajectory_verified"])
            path = p / "b" / "completed.jsonl"
            origin = path.read_text()
            data = json.loads(origin)
            extra = {"samples": 12, "public_state_sha256": hashlib.sha256(b"example").hexdigest()}
            data["result"]["metadata"]["robosched_integration_v1"] = extra
            path.write_text(json.dumps(data) + "\n")
            mismatch = audit_pairs(p / "a", p / "b")
            self.assertFalse(mismatch["trajectory_verified"])
            self.assertEqual(mismatch["trajectory_differences"]["public_state"], [["0", "0"]])
            extra["public_state_sha256"] = hashlib.sha256().hexdigest()
            path.write_text(json.dumps(data) + "\n")
            with self.assertRaisesRegex(ValueError, "public state"):
                audit_pairs(p / "b", p / "b")
            data = json.loads(origin)
            data["result"]["records"][0]["metrics"] = {"queries": 1}
            sample = hashlib.sha256(b"example").hexdigest()
            exchange = dict(requests=1, inputs=sample, chunks=sample)
            data["result"]["metadata"]["robosched_exchange_v1"] = exchange
            path.write_text(json.dumps(data) + "\n")
            self.assertTrue(audit_pairs(p / "b", p / "b")["trajectory_verified"])
            mismatch = audit_pairs(p / "a", p / "b")
            self.assertFalse(mismatch["trajectory_verified"])
            for name in ("exchange_inputs", "exchange_chunks"):
                self.assertEqual(mismatch["trajectory_differences"][name], [["0", "0"]])
            exchange["requests"] = 2
            path.write_text(json.dumps(data) + "\n")
            with self.assertRaisesRegex(ValueError, "exchange coverage"):
                audit_pairs(p / "b", p / "b")
            exchange["requests"] = 1
            exchange["chunks"] = hashlib.sha256().hexdigest()
            path.write_text(json.dumps(data) + "\n")
            with self.assertRaisesRegex(ValueError, "exchange chunks"):
                audit_pairs(p / "b", p / "b")
            path.write_text(origin)
            self.assertEqual(
                audit_pairs(p / "a", p / "c")["trajectory_differences"]["inputs"],
                [["0", "0"]],
            )
            # Even the same edit on both sides must not pass an audit.
            path = p / "a" / "manifest.json"
            original = path.read_text()
            data = json.loads(original)
            data["items"][0]["policy_seed"] += 1
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "checksum"):
                audit_pairs(p / "a", p / "a")
            path.write_text(original)
            path = p / "b" / "summary.json"
            data = json.loads(path.read_text())
            data["total_steps"] += 1
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "totals"):
                audit_pairs(p / "a", p / "b")
