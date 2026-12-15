"""Persistent worker route, checkpoint barrier and coalescing regressions."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from robosched.cli.pairs import audit_pairs, audit_partitions
from robosched.core.affinity import AffinityQueue
from robosched.serving.microbatch import ReturnWindow


def two_models():
    specs = {
        f"{ck}{g}": {
            "checkpoint_id": ck,
            "suite_id": "suite",
            "group_id": g,
            "ordinal": i,
        }
        for i, (ck, g) in enumerate([("a", "x"), ("a", "y"), ("b", "y"), ("b", "x")])
    }
    queue = AffinityQueue(specs)
    queue.load(specs)
    queue.reserve("n", 2, 2, "a")
    return queue


class PersistentRoutes(unittest.TestCase):
    def test_explicit_cross_suite_cache_never_matches_an_unrelated_group(self):
        items = {str(i): dict(checkpoint_id="a", suite_id=suite, group_id=g, ordinal=i)
                 for i, (suite, g) in enumerate([("s", "a"), ("s", "b"), ("t", "b")])}
        for hint, expected in [
            ([["s", "a"], ["t", "b"]], ("2", "hit")),
            ([["t", "b"]], ("1", "cold")),
            ([["s", "a"], ["t", "b"], ["s", "a"]], ("1", "cold")),
            ([["s", "a"], ["b"]], ("1", "cold")),
        ]:
            q = AffinityQueue(items)
            q.load(items)
            q.reserve("n", 1, 1, "a")
            q.complete("0", {"robosched_env_cache_v2": hint})
            self.assertEqual(q.reserve("n", 1, 1, "a")[0][1:], expected)

    def test_stage_barrier_drains_even_if_next_suite_has_idle_workers(self):
        items = {str(i): dict(checkpoint_id="a", suite_id="one" if i < 2 else "two",
                              group_id=str(i), ordinal=i) for i in range(5)}
        q = AffinityQueue(items, tail="staged")
        q.load(items)
        first = q.reserve("n", 4, 4, "a")
        self.assertEqual({r[1] for r in first}, {"0", "1"})
        q.complete("1")
        self.assertEqual(q.reserve("n", 4, 4, "a"), [])
        self.assertEqual(q.reserve("remote", 4, 4, "a"), [])
        q.complete("0")
        self.assertEqual({r[1] for r in q.reserve("n", 4, 4, "a")}, {"2", "3", "4"})
        q = AffinityQueue(items, tail="split")
        q.load(items)
        self.assertEqual(len(q.reserve("n", 4, 4, "a")), 4)

    def test_cross_checkpoint_hints_are_opt_in_and_wait_for_drain(self):
        q = two_models()
        q.complete("ax", {"robosched_env_cache_v1": ["x"]})
        self.assertEqual(q.reserve("n", 2, 1, "a"), [])
        q.complete("ay", {"robosched_env_cache_v1": ["y"]})
        self.assertEqual(
            q.reserve("n", 2, 2, "a"), [(0, "bx", "hit"), (1, "by", "hit")]
        )
        self.assertFalse(q.sim_cache)
        q = two_models()
        q.complete("ax")
        q.complete("ay", {"robosched_env_cache_v1": ["x", {}]})
        self.assertTrue(all(tag == "cold" for _, _, tag in q.reserve("n", 2, 2, "a")))

    def test_forget_all_hints_on_reconnect(self):
        q = two_models()
        q.complete("ax", {"robosched_env_cache_v1": ["x", "y"]})
        q.reclaim(["ay"])
        q.forget_node("n")
        self.assertFalse(q.sim_cache)
        self.assertFalse(q.resident)

    def test_real_subprocess_uses_reserved_worker_for_each_lease(self):
        # Invert task order between models. FIFO workers must not replace
        # coordinator-issued IDs even when both slots are free after drain.
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            worker = work / "simulate.py"
            worker.write_text("""
from robosched.worker import run_worker_loop
import hashlib
import time
cache = set()
def evaluate(ctx):
    time.sleep(0.01 if ctx.worker_id else 0.025)
    reused = ctx.group_id in cache
    cache.add(ctx.group_id)
    digest = hashlib.sha256(ctx.item_id.encode()).hexdigest()
    return {"success": True, "steps": 4, "metrics": {"reused": int(reused)},
            "metadata": {"robosched_env_cache_v1": sorted(cache),
            "robosched_trajectory_v1": {ctx.item_id+"-r0":
                dict(inputs=digest, actions=digest, states=digest)}}}
run_worker_loop(evaluate)
""")

            def run(policy):
                cmd = [
                    sys.executable,
                    "-m",
                    "robosched.cli.main",
                    "sweep",
                    "--continuous",
                    "--backend",
                    "persistent-cmd",
                    "--cmd",
                    shlex.join([sys.executable, str(worker)]),
                    "--tasks",
                    "0-1",
                    "--episodes",
                    "3",
                    "--node",
                    "n:cpu:2:1",
                    "--output-root",
                    str(work / policy),
                    "--checkpoints",
                    "first",
                    "second",
                    "--budget-mode",
                    "exact",
                    "--protocol-id",
                    "route-test",
                    "--policy",
                    policy,
                    "--speculative-mode",
                    "off",
                    "--pilot-episodes-per-task",
                    "0",
                    "--benchmark",
                    "libero",
                    "--suite",
                    "libero_10",
                ]
                if policy == "worker_affinity":
                    cmd.extend(["--affinity-tail", "wait"])
                subprocess.run(cmd, check=True, capture_output=True, timeout=45)
                result = work / policy / "continuous__libero_10"
                meta = json.loads((result / "manifest.json").read_text())
                self.assertEqual((meta["benchmark"], meta["suite"]), ("libero", "libero_10"))
                return result

            ref, candidate = run("central_fifo"), run("worker_affinity")
            self.assertTrue(audit_pairs(ref, candidate)["trajectory_verified"])
            with self.assertRaisesRegex(ValueError, "disjoint"):
                audit_partitions([ref, ref], candidate)
            rows = [
                json.loads(line)["result"]
                for line in (candidate / "completed.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(rows), 12)
            self.assertEqual(
                sum(r["records"][0]["metrics"]["reused"] for r in rows), 10
            )
            self.assertEqual(len({(r["group_id"], r["worker_id"]) for r in rows}), 2)


class TestReturnWindow(unittest.TestCase):
    def test_stale_returns_do_not_extend_head_request(self):
        w = ReturnWindow()
        w.service_s = 0.2
        w.gaps.extend([0.21, 0.21, 0.21])
        req = SimpleNamespace(client=1, arrived=1.0)
        w.replies = {1: (0.83, "a", 0.2), 2: (0.84, "b", 0.2)}
        self.assertGreater(w.deadline([req], 1.0, 0.07), 1.03)
        self.assertLessEqual(w.deadline([req], 1.035, 0.07), 1.07)
        self.assertLessEqual(w.deadline([req], 1.085, 0.07), 1.07)
        w.replies.pop(2)
        self.assertLess(w.deadline([req], 1.0, 0.07), 1.01)

    def test_reset_between_episodes_is_not_a_simulation_sample(self):
        w = ReturnWindow()
        for ts, episode in [(0, "A"), (0.35, "A"), (3, "B")]:
            req = SimpleNamespace(client=1, arrived=ts, obs={"episode_key": episode})
            w.observe([req], ts + 0.02, ts + 0.1)
        self.assertEqual(len(w.gaps), 1)
        self.assertAlmostEqual(w.gaps[0], 0.25)
        self.assertIsNone(w.replies[1][2])


class TestServiceGuards(unittest.TestCase):
    def test_checkpoint_guard_checks_actual_execution(self):
        from robosched.serving.microbatch import (
            MicroBatchPolicyClient,
            MicroBatchPolicyServer,
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.sock"
            calls = []

            def apply(rows):
                calls.append(len(rows))
                return [[row["id"]] for row in rows]

            server = MicroBatchPolicyServer(
                apply,
                socket_path=path,
                max_batch_size=4,
                adaptive_wait=True,
                canonical_batch=True,
                initial_checkpoint="A",
                reload_fn=lambda ck: None,
            )
            server.start()
            self.addCleanup(server.stop)
            client = MicroBatchPolicyClient(path)
            self.addCleanup(client.close)
            self.assertEqual(
                client.act({"id": 1}, expected_checkpoint="A")["action"], [1]
            )
            client.reload_checkpoint("B")
            with self.assertRaisesRegex(RuntimeError, "different policy checkpoint"):
                client.act({"id": 2}, expected_checkpoint="A")
            self.assertEqual(
                client.act({"id": 3}, expected_checkpoint="B")["action"], [3]
            )
            self.assertEqual(calls, [4, 4])
            self.assertEqual(client.stats()["slot_utilization"], 0.25)

    def test_live_socket_feeds_the_window_and_excludes_episode_boundaries(self):
        from robosched.serving.microbatch import (
            MicroBatchPolicyClient,
            MicroBatchPolicyServer,
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.sock"
            server = MicroBatchPolicyServer(
                lambda rows: [[1] for _ in rows],
                socket_path=path,
                max_batch_size=4,
                adaptive_wait=True,
                max_wait_ms=5.0,
            )
            server.start()
            try:
                with (
                    MicroBatchPolicyClient(path) as c,
                    MicroBatchPolicyClient(path) as peer,
                ):
                    peer.stats()
                    for episode in ("A", "A", "A", "A", "B", "B"):
                        c.act({"episode_key": episode})
                    report = c.stats()
                    self.assertEqual(report["gap_samples"], 4)
                    self.assertEqual(report["prediction_batches"], 2)
                    self.assertEqual(report["requests"], 6)
            finally:
                server.stop()
