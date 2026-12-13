"""Checks for exact scheduling, transport recovery, instrumentation, and overlap."""

import http.client
import io
import json
import math
import random
import tempfile
import threading
from collections import deque
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import MagicMock, patch
from importlib.util import find_spec

from robosched.backends.roboscope import RoboScopeNodePoolHandle
from robosched.backends.vecenv import (
    AutoRefillVecEnvRunner,
    VecEnvEvalBackend,
    VecStepOutput,
)
from robosched.core.estimator import CostEstimator
from robosched.core.planner import _DrainSnapshot, estimate_node_ert_s
from robosched.core.types import NodeState, WorkItemSpec
from robosched import profiling
from robosched.runtime.agent import _post_completions
from robosched.runtime.coordinator import CoordinatorState
from robosched.runtime.transport import HTTPJsonPool


class TestPlanner(TestCase):
    def test_tail_score_matches_recomputation(self):
        rng = random.Random(90)
        est = CostEstimator()
        for k in (1, 2, 8, 16):
            for n in (0, 1, 3, 20, 100):
                for _ in range(12):
                    data = {
                        str(i): dict(
                            group_id=str(i % 5),
                            cost_hint=rng.choice([5, 9, 11, 13, rng.random() * 2000]),
                            max_steps=1200,
                        )
                        for i in range(n + 15)
                    }
                    node = NodeState(
                        "n", "cpu", k, 1, est_worker_rate=120.0, est_pool_rate=120.0 * k
                    )
                    leases = rng.randint(0, min(k, n))
                    node.leased_items = {str(i): 1.0 for i in range(leases)}
                    node.inflight_progress = {
                        str(i): (20 + i, 1200) for i in range(0, leases, 2)
                    }
                    node.assigned_backlog = list(data)[leases:n]
                    snap = _DrainSnapshot(node, data, est, 3.0, 6)
                    for size in range(7):
                        delete = rng.sample(
                            node.assigned_backlog, min(n - leases, size)
                        )
                        add = rng.sample(list(data)[n:], size)
                        for src, dst in [(delete, []), ([], add), (delete, add)]:
                            exact = estimate_node_ert_s(
                                node,
                                data,
                                est,
                                3.0,
                                remove_item_ids=set(src),
                                add_item_ids=dst,
                                extra_switch_s=0.2,
                            )
                            got = snap.score(remove=src, add=dst, switch=0.2)
                            self.assertTrue(
                                math.isclose(got, exact, rel_tol=1e-11, abs_tol=1e-10),
                                (k, n, exact, got),
                            )
                    with self.assertRaises(ValueError):
                        snap.score(remove=["x"] * 7)


class TestAgent(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        items = [WorkItemSpec(i, str(i), "g", {}) for i in range(8)]
        self.state = CoordinatorState(
            policy="central_fifo",
            items=items,
            expected_nodes=1,
            backend=VecEnvEvalBackend(
                items=items, env_factory=lambda: None, policy_factory=lambda: None
            ),
            output_dir=self.out,
            pilot_episodes_per_task=0,
        )
        self.addCleanup(self.state.close)
        self.state.register_node(dict(node_id="n", gpu_device="0", concurrency=4))
        self.state.mark_ready("n")

    def test_pull_retry_after_lost_http_response(self):
        conn = MagicMock()
        requests = []

        def send(method, path, body, headers):
            payload = json.loads(body)
            reply = self.state.pull_work(**payload)
            requests.append((payload, reply))

        conn.request.side_effect = send
        ok = MagicMock(status=200)
        ok.read.side_effect = lambda: json.dumps(requests[-1][1]).encode()
        conn.getresponse.side_effect = [http.client.RemoteDisconnected(), ok, ok]
        pool = HTTPJsonPool()
        self.addCleanup(pool.close_thread)
        url = "http://localhost/pull"
        request = dict(node_id="n", want=2)
        with patch.object(pool, "_connect", return_value=conn):
            first = pool.request(url, request)
            self.assertEqual(requests[0], requests[1])
            self.assertEqual(len(self.state.nodes["n"].leased_items), 2)
            second = pool.request(url, request)
        self.assertNotIn("request_id", request)
        self.assertNotEqual(first["items"], second["items"])
        self.assertEqual(len(self.state.nodes["n"].leased_items), 4)

    def test_failed_write_keeps_lease_and_one_wave_one_width(self):
        items = self.state.pull_work("n", 4)["items"]
        results = [
            dict(
                item_id=it["item_id"],
                group_id="g",
                worker_id=i,
                records=[
                    dict(
                        record_id=it["item_id"], steps=2, success=True, elapsed_s=0.002
                    )
                ],
            )
            for i, it in enumerate(items)
        ]
        data = dict(node_id="n", results=results)
        with patch.object(self.state.wal, "append", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                self.state.report_many(data)
        self.assertEqual(len(self.state.nodes["n"].leased_items), 4)
        self.assertFalse(self.state.completed_results)
        self.state.report_many(data)
        self.state.report_many(data)
        self.assertEqual(self.state.nodes["n"].batch_rate_samples, {4: [1000.0] * 4})
        self.assertEqual(self.state.status_snapshot()["live_success_rate"], 1.0)
        self.assertEqual(self.state.status_snapshot()["completed_items"], 4)

    def test_finalization_failure_unblocks_server_and_stays_failed(self):
        with patch.object(
            self.state.backend, "aggregate", side_effect=ValueError("aggregate error")
        ):
            first = self.state.pull_work("n", 4)["items"]
            second = self.state.pull_work("n", 4)["items"]
            data = {
                "node_id": "n",
                "results": [
                    dict(
                        item_id=it["item_id"],
                        group_id="g",
                        records=[
                            dict(
                                record_id=it["item_id"],
                                steps=2,
                                success=True,
                                elapsed_s=0.1,
                            )
                        ],
                    )
                    for it in first + second
                ],
            }
            with self.assertRaisesRegex(ValueError, "aggregate error"):
                self.state.report_many(data)
        self.assertEqual(self.state.phase, "failed")
        self.assertTrue(self.state.done_event.is_set())
        self.assertFalse((self.out / "summary.json").exists())
        self.assertEqual(
            len((self.out / "completed.jsonl").read_text().splitlines()), 8
        )
        with self.assertRaisesRegex(RuntimeError, "finalization failed"):
            self.state.report_many(data)

    def test_setup_failure_releases_environment(self):
        backend = self.state.backend
        env = MagicMock()
        backend._env_factory = MagicMock(return_value=env)
        backend._policy_factory = MagicMock(side_effect=RuntimeError("policy"))
        with self.assertRaisesRegex(RuntimeError, "policy"):
            backend.setup_node(gpu_device="cpu", concurrency=2, scratch_dir=self.out)
        env.close.assert_called_once()
        self.assertIsNone(backend._env)

    def test_legacy_and_rejected_ack(self):
        with patch(
            "robosched.runtime.agent.http_json", return_value={"ok": True}
        ) as rpc:
            self.assertEqual(
                _post_completions("http://x", "n", None, [{}, {}], False)[1], 2
            )
            self.assertTrue(
                all(call.args[0].endswith("/complete") for call in rpc.call_args_list)
            )
            rpc.return_value = {"ok": False}
            with self.assertRaises(RuntimeError):
                _post_completions("http://x", "n", None, [{}, {}], True)

    def test_bounded_profile_and_collection(self):
        s = random.getstate()
        stream = io.StringIO()
        with redirect_stdout(stream), profiling.process(True):
            for i in range(5000):
                profiling.record("sample", 0.001 * i)
            self.assertLessEqual(len(profiling._current.stages["sample"][-1]), 2048)
            with self.assertRaises(ValueError):
                profiling.call("bad", int, "payload-do-not-log")
        self.assertEqual(s, random.getstate())
        self.assertNotIn("payload-do-not-log", stream.getvalue())
        (self.out / "n.log").write_text("hello\n" + stream.getvalue())
        profiling.collect(self.out, ["n", "missing"], 0.0, 1.0)
        raw = json.loads((self.out / "profile.json").read_text())
        row = raw["nodes"]["n"]["stages"]["sample"]
        self.assertEqual((row["calls"], row["max_ms"]), (5000, 4999.0))
        self.assertIsNone(raw["nodes"]["missing"])
        self.assertIsNone(profiling._current)
        from robosched.cli.analyze import format_profile

        text = format_profile(self.out)
        self.assertIn("missing process report", text)
        self.assertIn("sample", text)
        self.assertIn("p95 ms", text)


class TestOverlap(TestCase):
    def run_slots(self, mode):
        todo = deque(WorkItemSpec(i, str(i), "g", {"h": i % 4 + 3}) for i in range(19))
        live = {}
        results = []
        cancelled = set()
        trace = []

        def reset(indices, items):
            for idx, it in zip(indices, items, strict=True):
                live[idx] = (it.ordinal, 0, it.payload["h"])
            return [live[idx][:2] for idx in indices]

        def step(indices, actions):
            self.assertEqual(actions, [live[idx][:2] for idx in indices])
            for i in indices:
                key, t, h = live[i]
                trace.append((key, t))
                live[i] = key, t + 1, h
            return VecStepOutput(
                [live[i][:2] for i in indices],
                [live[i][1] == live[i][2] for i in indices],
                [True] * len(indices),
                [1] * len(indices),
            )

        def progress(rows):
            if "0" in rows and rows["0"][0] == 1:
                cancelled.add("0")

        runner = AutoRefillVecEnvRunner(
            env=SimpleNamespace(num_envs=5, reset_slots=reset, step_slots=step),
            act_batch_fn=lambda observations, items: list(observations),
            pull_items_fn=lambda n: [todo.popleft() for _ in range(min(n, len(todo)))],
            report_complete_fn=lambda row: results.append(
                (row["item_id"], row["records"][0]["steps"])
            ),
            progress_fn=progress,
            is_cancelled_fn=cancelled.__contains__,
            overlap_min_batch=mode,
        )
        stats = runner.run_until_drained()
        self.assertEqual(stats["completed_episodes"], 18)
        self.assertEqual(stats["cancelled_episodes"], 1)
        self.assertFalse(
            any(th.name.startswith("robosched-step") for th in threading.enumerate())
        )
        return results, trace

    def test_cancel_and_refill_never_reuse_stale_actions(self):
        self.assertEqual(self.run_slots(0), self.run_slots(3))


@skipUnless(find_spec("roboscope_kit"), "optional Kit")
class TestKit(TestCase):
    def test_failed_switch_keeps_previous_identity_and_closes_new_pool(self):
        backend = SimpleNamespace(
            benchmark="libero", suite="libero_spatial", checkpoint_path=Path("old")
        )
        old = MagicMock()
        handle = RoboScopeNodePoolHandle(MagicMock(), old, {}, 0.0, 0.0, backend)
        with (
            patch("roboscope_kit.benchmark_specs.get_benchmark_spec"),
            patch(
                "roboscope_kit.runtime.benchmark.policy_process.PolicyProcessAdapter"
            ),
            patch("roboscope_kit.runtime.benchmark.processes.InferencePool") as cls,
        ):
            cls.return_value.ensure_healthy.side_effect = RuntimeError("failed reload")
            with self.assertRaisesRegex(RuntimeError, "failed reload"):
                handle.switch_checkpoint(Path("new"))
            cls.return_value.stop.assert_called_once()
        self.assertEqual(backend.checkpoint_path, Path("old"))
        old.stop.assert_called_once()


class TestOpenPI(TestCase):
    def test_client_lifetime_and_failure(self):
        from robosched.backends.openpi import OpenPIEpisodeBackend

        env = MagicMock()
        env.reset.return_value = {"obs": 1}
        env.step.return_value = (None, 0, True, {"success": True})
        clients = []

        def create(*_):
            client = MagicMock()
            client.infer.return_value = {"actions": [0]}
            clients.append(client)
            return client

        be = OpenPIEpisodeBackend(
            items=[],
            env_factory=lambda *_: env,
            policy_client_factory=create,
            reuse_policy_client=True,
        )

        def episode(i, worker=0, ck="default"):
            return be.execute_item(
                WorkItemSpec(i, str(i), "g", {}, checkpoint_id=ck),
                worker_id=worker,
                gpu_device="cpu",
                scratch_dir=Path("."),
            )

        episode(0)
        episode(1)
        self.assertEqual(len(clients), 1)
        clients[0].close.assert_not_called()
        episode(2, 1)
        episode(3, 0, "second")
        self.assertEqual(len(clients), 3)
        clients[0].close.assert_called_once()
        clients[1].infer.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            episode(4, 1)
        clients[1].close.assert_called_once()
        episode(5, 1)
        self.assertEqual(len(clients), 4)
        be.teardown_node()
        for client in clients:
            client.close.assert_called_once()
        self.assertEqual(env.close.call_count, 6)

    def test_client_creation_failure_closes_env(self):
        from robosched.backends.openpi import OpenPIEpisodeBackend

        env = MagicMock()
        be = OpenPIEpisodeBackend(
            items=[],
            env_factory=lambda *_: env,
            policy_client_factory=MagicMock(side_effect=OSError),
        )
        with self.assertRaises(OSError):
            be.execute_item(
                WorkItemSpec(0, "0", "g", {}),
                worker_id=0,
                gpu_device="cpu",
                scratch_dir=Path("."),
            )
        env.close.assert_called_once()

    def test_websocket_receive_has_deadline_and_drops_stale_responses(self):
        from robosched.backends.openpi import OpenPIWebSocketClient

        client = OpenPIWebSocketClient("ws://unused", timeout_s=0.125)
        client._ws = ws = MagicMock()
        client._packer = lambda _: b"x"
        ws.recv.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            client.infer({})
        ws.recv.assert_called_once_with(timeout=0.125)
        ws.close.assert_called_once()
        self.assertIsNone(client._ws)
