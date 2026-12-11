"""End-to-end distributed HTTP tests: streaming pilot, node crash recovery, WAL --resume, dynamic join/drain."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from robosched.backends.base import PythonFuncBackend
from robosched.core.types import WorkItemSpec
from robosched.core.wal import CompletionWAL
from robosched.runtime.agent import run_python_agent
from robosched.runtime.coordinator import CoordinatorState, run_coordinator_server
from robosched.runtime.transport import http_json


def _make_mock_backend(
    *,
    num_tasks: int = 6,
    episodes: int = 4,
    step_s: float = 0.0004,
    fail_node_after: tuple[str, int] | None = None,
) -> PythonFuncBackend:
    task_steps = {f"task-{t:04d}": (500 if t == 0 else 140 + t * 30) for t in range(num_tasks)}
    items: list[WorkItemSpec] = []
    ordinal = 0
    for ep in range(episodes):
        for t in range(num_tasks):
            gid = f"task-{t:04d}"
            items.append(
                WorkItemSpec(
                    ordinal=ordinal,
                    item_id=f"{gid}-ep-{ep:04d}",
                    group_id=gid,
                    payload={"t": t, "ep": ep},
                    expected_results=1,
                )
            )
            ordinal += 1

    counts: dict[str, int] = {}
    lock = threading.Lock()

    def runner(item: WorkItemSpec, worker_id: int, gpu_device: str, scratch_dir: Path) -> dict[str, Any]:
        if fail_node_after is not None and gpu_device == fail_node_after[0]:
            with lock:
                counts[gpu_device] = counts.get(gpu_device, 0) + 1
                if counts[gpu_device] >= fail_node_after[1]:
                    raise RuntimeError(f"Simulated crash on gpu={gpu_device}")
        steps = task_steps[item.group_id]
        slow = 2.2 if gpu_device == "slow" else 1.0
        t0 = time.monotonic()
        time.sleep(steps * step_s * slow)
        return {"success": True, "steps": steps, "elapsed_s": time.monotonic() - t0}

    return PythonFuncBackend(items=items, runner_fn=runner, benchmark="mock", suite="e2e")


def _wait_ready_port(output_dir: Path, timeout_s: float = 10.0) -> int:
    ready_file = output_dir / "coordinator.ready"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if ready_file.is_file():
            return int(json.loads(ready_file.read_text(encoding="utf-8"))["port"])
        time.sleep(0.02)
    raise TimeoutError("coordinator.ready not created")


class TestDistributedE2E(unittest.TestCase):
    def test_streaming_pilot_eliminates_barrier_idle_and_completes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            backend = _make_mock_backend(num_tasks=6, episodes=4, step_s=0.0005)
            out_stream = root / "stream"
            state = CoordinatorState(
                policy="cost_aware_rebalance",
                items=backend.list_items(),
                expected_nodes=3,
                output_dir=out_stream,
                backend=backend,
                pilot_episodes_per_task=1,
                pilot_mode="streaming",
                lease_timeout_s=10.0,
            )
            coord_th = threading.Thread(
                target=run_coordinator_server,
                kwargs={"state": state, "host": "127.0.0.1", "port": 0, "shutdown_grace_s": 0.3},
                daemon=True,
            )
            coord_th.start()
            port = _wait_ready_port(out_stream)
            url = f"http://127.0.0.1:{port}"

            agents = [
                threading.Thread(
                    target=run_python_agent,
                    kwargs={
                        "backend": backend,
                        "node_id": nid,
                        "base_url": url,
                        "gpu_device": gpu,
                        "concurrency": k,
                        "replicas": 1,
                        "cpu_cores": 2,
                        "scratch_dir": out_stream / "nodes" / nid,
                        "poll_interval_s": 0.01,
                        "heartbeat_interval_s": 0.5,
                    },
                )
                for nid, gpu, k in [("node0", "fast0", 3), ("node1", "fast1", 2), ("node2", "slow", 1)]
            ]
            for a in agents:
                a.start()
            for a in agents:
                a.join(timeout=20)
            coord_th.join(timeout=10)

            summary = json.loads((out_stream / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["integrity"]["coverage_verified"])
            self.assertTrue(summary["integrity"]["uniqueness_verified"])
            self.assertEqual(summary["total_episodes"], 24)
            self.assertEqual(summary["pilot_mode"], "streaming")
            self.assertGreater(summary["pilot_stream_assigned"], 0)

    def test_node_crash_lease_expiry_and_automatic_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fault_run"
            # node2 ("crash_gpu") will stop responding after 1 item!
            backend = _make_mock_backend(num_tasks=6, episodes=3, step_s=0.0008)
            state = CoordinatorState(
                policy="cost_aware_rebalance",
                items=backend.list_items(),
                expected_nodes=3,
                output_dir=out_dir,
                backend=backend,
                pilot_episodes_per_task=1,
                pilot_mode="streaming",
                lease_timeout_s=1.0,
            )
            coord_th = threading.Thread(
                target=run_coordinator_server,
                kwargs={"state": state, "host": "127.0.0.1", "port": 0, "shutdown_grace_s": 0.3},
                daemon=True,
            )
            coord_th.start()
            port = _wait_ready_port(out_dir)
            url = f"http://127.0.0.1:{port}"

            # Start two healthy agents + one rogue node that pulls an item and goes silent (simulating SIGKILL).
            def dying_node() -> None:
                http_json(
                    f"{url}/register",
                    {"node_id": "node2", "gpu_device": "dead", "concurrency": 1, "replicas": 1},
                )
                while True:
                    if http_json(f"{url}/ready", {"node_id": "node2"}).get("go"):
                        break
                    time.sleep(0.02)
                # Pull until assigned at least 1 item, then immediately "die" without completing!
                for _ in range(200):
                    resp = http_json(f"{url}/pull", {"node_id": "node2", "want": 1})
                    if resp.get("action") == "assign" and resp.get("items"):
                        break
                    if resp.get("action") == "done":
                        break
                    time.sleep(0.02)

            t_dead = threading.Thread(target=dying_node)
            healthy = [
                threading.Thread(
                    target=run_python_agent,
                    kwargs={
                        "backend": backend,
                        "node_id": nid,
                        "base_url": url,
                        "gpu_device": "fast",
                        "concurrency": 2,
                        "replicas": 1,
                        "cpu_cores": 2,
                        "scratch_dir": out_dir / "nodes" / nid,
                        "poll_interval_s": 0.01,
                        "heartbeat_interval_s": 0.3,
                    },
                )
                for nid in ("node0", "node1")
            ]
            t_dead.start()
            for a in healthy:
                a.start()
            t_dead.join(timeout=10)
            for a in healthy:
                a.join(timeout=20)
            coord_th.join(timeout=10)

            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["integrity"]["coverage_verified"])
            self.assertEqual(summary["total_episodes"], 18)
            self.assertEqual(summary["fault_recoveries"], 1)
            self.assertEqual(summary["per_node"]["node2"]["status"], "dead")
            self.assertGreaterEqual(summary["per_node"]["node2"]["requeued_on_failure"], 1)

    def test_wal_resume_skips_completed_items_and_verifies_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "resume_run"
            backend = _make_mock_backend(num_tasks=6, episodes=4, step_s=0.0003)
            items = backend.list_items()

            # Pre-seed WAL with first 12 of 24 items (simulating hard interruption at 50%).
            wal = CompletionWAL(out_dir / "completed.jsonl", async_commit=False)
            for it in items[:12]:
                wal.append(
                    item_id=it.item_id,
                    node_id="prev_node0",
                    source="local",
                    t_s=1.0,
                    result={
                        "item_id": it.item_id,
                        "group_id": it.group_id,
                        "worker_id": 0,
                        "records": [
                            {
                                "record_id": f"{it.item_id}-r0",
                                "group_id": it.group_id,
                                "success": True,
                                "steps": 200,
                                "elapsed_s": 0.1,
                            }
                        ],
                    },
                )

            state = CoordinatorState(
                policy="cost_aware_rebalance",
                items=items,
                expected_nodes=2,
                output_dir=out_dir,
                backend=backend,
                pilot_episodes_per_task=1,
                pilot_mode="streaming",
                resume=True,
                lease_timeout_s=10.0,
            )
            coord_th = threading.Thread(
                target=run_coordinator_server,
                kwargs={"state": state, "host": "127.0.0.1", "port": 0, "shutdown_grace_s": 0.3},
                daemon=True,
            )
            coord_th.start()
            port = _wait_ready_port(out_dir)
            url = f"http://127.0.0.1:{port}"

            agents = [
                threading.Thread(
                    target=run_python_agent,
                    kwargs={
                        "backend": backend,
                        "node_id": nid,
                        "base_url": url,
                        "gpu_device": "fast",
                        "concurrency": 2,
                        "replicas": 1,
                        "cpu_cores": 2,
                        "scratch_dir": out_dir / "nodes" / nid,
                        "poll_interval_s": 0.01,
                        "heartbeat_interval_s": 0.5,
                    },
                )
                for nid in ("node0", "node1")
            ]
            for a in agents:
                a.start()
            for a in agents:
                a.join(timeout=20)
            coord_th.join(timeout=10)

            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["integrity"]["coverage_verified"])
            self.assertEqual(summary["total_episodes"], 24)
            self.assertEqual(summary["resumed_items"], 12)
            executed_fresh = sum(n["completed_items"] for n in summary["per_node"].values())
            self.assertEqual(executed_fresh, 12)

    def test_dynamic_mid_run_join_and_graceful_drain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "elastic_run"
            backend = _make_mock_backend(num_tasks=6, episodes=4, step_s=0.0008)
            state = CoordinatorState(
                policy="cost_aware_rebalance",
                items=backend.list_items(),
                expected_nodes=2,
                output_dir=out_dir,
                backend=backend,
                pilot_episodes_per_task=1,
                pilot_mode="streaming",
                lease_timeout_s=10.0,
            )
            coord_th = threading.Thread(
                target=run_coordinator_server,
                kwargs={"state": state, "host": "127.0.0.1", "port": 0, "shutdown_grace_s": 0.3},
                daemon=True,
            )
            coord_th.start()
            port = _wait_ready_port(out_dir)
            url = f"http://127.0.0.1:{port}"

            t0 = threading.Thread(
                target=run_python_agent,
                kwargs={
                    "backend": backend,
                    "node_id": "node0",
                    "base_url": url,
                    "gpu_device": "fast",
                    "concurrency": 2,
                    "replicas": 1,
                    "cpu_cores": 2,
                    "scratch_dir": out_dir / "nodes" / "node0",
                    "poll_interval_s": 0.01,
                    "heartbeat_interval_s": 0.5,
                },
            )
            t1 = threading.Thread(
                target=run_python_agent,
                kwargs={
                    "backend": backend,
                    "node_id": "node1",
                    "base_url": url,
                    "gpu_device": "slow",
                    "concurrency": 1,
                    "replicas": 1,
                    "cpu_cores": 2,
                    "scratch_dir": out_dir / "nodes" / "node1",
                    "poll_interval_s": 0.01,
                    "heartbeat_interval_s": 0.5,
                },
            )
            t0.start()
            t1.start()

            # Wait deterministically until evaluation has started and node1 is active before draining/joining.
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                st = http_json(f"{url}/status")
                if st.get("phase") in ("pilot", "main") and "node1" in st.get("nodes", {}) and st.get("completed_items", 0) >= 1:
                    break
                time.sleep(0.02)
            drain_resp = http_json(f"{url}/drain", {"node_id": "node1"})
            self.assertTrue(drain_resp["ok"])

            t2 = threading.Thread(
                target=run_python_agent,
                kwargs={
                    "backend": backend,
                    "node_id": "node2",
                    "base_url": url,
                    "gpu_device": "fast",
                    "concurrency": 2,
                    "replicas": 1,
                    "cpu_cores": 2,
                    "scratch_dir": out_dir / "nodes" / "node2",
                    "poll_interval_s": 0.01,
                    "heartbeat_interval_s": 0.5,
                },
            )
            t2.start()

            for a in (t0, t1, t2):
                a.join(timeout=25)
            coord_th.join(timeout=10)

            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["integrity"]["coverage_verified"])
            self.assertEqual(summary["total_episodes"], 24)
            self.assertEqual(summary["per_node"]["node1"]["status"], "draining")
            self.assertTrue(summary["per_node"]["node2"]["joined_mid_run"])
            self.assertGreater(summary["per_node"]["node2"]["completed_items"], 0)

    def test_async_zero_barrier_start_and_speculative_tail_and_fast_wal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "async_spec"
            backend = _make_mock_backend(num_tasks=6, episodes=3, step_s=0.0005)
            state = CoordinatorState(
                policy="cost_aware_rebalance",
                items=backend.list_items(),
                expected_nodes=3,
                output_dir=out_dir,
                backend=backend,
                pilot_episodes_per_task=1,
                pilot_mode="streaming",
                start_mode="async",
                speculative_tail=True,
                rebalance_interval_s=0.1,
                lease_timeout_s=10.0,
            )
            coord_th = threading.Thread(
                target=run_coordinator_server,
                kwargs={"state": state, "host": "127.0.0.1", "port": 0, "shutdown_grace_s": 0.3},
                daemon=True,
            )
            coord_th.start()
            port = _wait_ready_port(out_dir)
            url = f"http://127.0.0.1:{port}"

            # Start node0 immediately; delay node1 & node2 startup by 0.25s to verify async start!
            t0 = threading.Thread(
                target=run_python_agent,
                kwargs={
                    "backend": backend,
                    "node_id": "node0",
                    "base_url": url,
                    "gpu_device": "fast",
                    "concurrency": 2,
                    "replicas": 1,
                    "cpu_cores": 2,
                    "scratch_dir": out_dir / "nodes" / "node0",
                    "poll_interval_s": 0.01,
                    "heartbeat_interval_s": 0.5,
                },
            )
            t0.start()
            # Wait until node0 has actually started evaluating before joining late agents.
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                st = http_json(f"{url}/status")
                if st.get("phase") in ("pilot", "main"):
                    break
                time.sleep(0.02)
            time.sleep(0.15)

            late_agents = [
                threading.Thread(
                    target=run_python_agent,
                    kwargs={
                        "backend": backend,
                        "node_id": nid,
                        "base_url": url,
                        "gpu_device": gpu,
                        "concurrency": k,
                        "replicas": 1,
                        "cpu_cores": 2,
                        "scratch_dir": out_dir / "nodes" / nid,
                        "poll_interval_s": 0.01,
                        "heartbeat_interval_s": 0.5,
                    },
                )
                for nid, gpu, k in [("node1", "fast", 2), ("node2", "slow", 1)]
            ]
            for a in late_agents:
                a.start()
            t0.join(timeout=20)
            for a in late_agents:
                a.join(timeout=20)
            coord_th.join(timeout=10)

            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["integrity"]["coverage_verified"])
            self.assertEqual(summary["total_episodes"], 18)
            self.assertEqual(summary["start_mode"], "async")
            # Async group-commit WAL keeps coordinator mean RPC compute time low (even on shared CI VMs).
            self.assertLess(summary["coordinator_rpc"]["mean_ms"], 50.0)


if __name__ == "__main__":
    unittest.main()
