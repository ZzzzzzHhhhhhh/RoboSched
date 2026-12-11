"""End-to-end tests for v1.0 runtime, zero-copy SHM micro-batching, persistent-cmd,
Auto-Refill VecEnv, continuous multi-checkpoint SAVI sweeps, and HTML/LaTeX reporting.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from robosched.backends.base import PythonFuncBackend
from robosched.backends.vecenv import AutoRefillVecEnvRunner, VecStepOutput, VectorizedEnvAdapter
from robosched.cli.report import format_latex_table, generate_html_report
from robosched.core.types import WorkItemSpec
from robosched.runtime.agent import run_python_agent
from robosched.runtime.coordinator import CoordinatorState, run_coordinator_server
from robosched.serving import MicroBatchPolicyClient, serve_policy


REPO_ROOT = Path(__file__).resolve().parents[1]
PERSISTENT_DEMO = REPO_ROOT / "examples" / "persistent_cmd_worker_demo.py"


def _wait_ready_port(output_dir: Path, timeout_s: float = 10.0) -> int:
    ready_file = output_dir / "coordinator.ready"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if ready_file.is_file():
            return int(json.loads(ready_file.read_text(encoding="utf-8"))["port"])
        time.sleep(0.02)
    raise TimeoutError("coordinator.ready not created")


class TestV1RuntimeAndBackends(unittest.TestCase):
    def test_zero_copy_shm_microbatch_server_coalesces_and_reloads(self) -> None:
        reloaded: list[str] = []

        def act_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
            time.sleep(0.015)
            out = []
            for obs in batch:
                raw_frame = obs["frames"]["primary"]
                # Verify frame integrity (first byte matches worker_id).
                first_byte = int(raw_frame.flat[0]) if hasattr(raw_frame, "flat") else int(raw_frame[0])
                out.append({"wid_echo": first_byte, "step": obs["step"]})
            return out

        with tempfile.TemporaryDirectory() as tmp:
            sock = Path(tmp) / "policy.sock"
            srv = serve_policy(
                act_batch,
                socket_path=sock,
                max_batch_size=6,
                max_wait_ms=25.0,
                reload_fn=reloaded.append,
            )
            try:
                errors: list[BaseException] = []
                barrier = threading.Barrier(6, timeout=10.0)

                def worker(wid: int) -> None:
                    try:
                        frame = bytes([wid]) * 4096
                        with MicroBatchPolicyClient(sock) as client:
                            for s in range(4):
                                barrier.wait()
                                resp = client.act({"step": s}, frames={"primary": frame})
                                self.assertEqual(resp["action"]["wid_echo"], wid)
                                self.assertEqual(resp["action"]["step"], s)
                    except BaseException as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=15)
                self.assertEqual(errors, [])

                with MicroBatchPolicyClient(sock) as admin:
                    r_resp = admin.reload_checkpoint("/ckpts/step_50k")
                    self.assertEqual(r_resp["checkpoint"], "/ckpts/step_50k")
                    st = admin.stats()
                self.assertEqual(st["requests"], 24)
                self.assertGreater(st["avg_batch_size"], 1.5)
                self.assertEqual(reloaded, ["/ckpts/step_50k"])
            finally:
                srv.stop()

    def test_persistent_cmd_cli_continuous_sweep_and_html_latex_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_root = root / "sweep_out"
            env = {
                **os.environ,
                "PYTHONPATH": str(REPO_ROOT / "src"),
                "ROBOSCHED_DEMO_STEP_MS": "0.02",
            }
            cmd = [
                sys.executable,
                "-m",
                "robosched.cli.main",
                "sweep",
                "--continuous",
                "--backend",
                "persistent-cmd",
                "--tasks",
                "pick_cube,open_drawer,stack_blocks",
                "--episodes",
                "8",
                "--checkpoints",
                "ckpt_early_weak",
                "ckpt_best_strong",
                "--cmd",
                f"{sys.executable} {PERSISTENT_DEMO}",
                "--node",
                "gpu0:0:2:1",
                "--node",
                "gpu1:1:2:1",
                "--start-mode",
                "async",
                "--speculative-mode",
                "seed_coupled",
                "--budget-mode",
                "adaptive-savi",
                "--savi-min-rounds",
                "3",
                "--status-interval-s",
                "60",
                "--output-root",
                str(out_root),
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")

            run_dir = out_root / "continuous__default"
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["integrity"]["coverage_verified"])
            self.assertEqual(summary["budget_mode"], "adaptive-savi")
            self.assertEqual(summary["speculative_mode"], "seed_coupled")
            self.assertEqual(len(summary["checkpoints"]), 2)
            self.assertIsNotNone(summary["savi"])

            # Verify HTML report & LaTeX table exporters work cleanly on the completed run!
            html_out = root / "report.html"
            generate_html_report([run_dir], html_out)
            html_text = html_out.read_text(encoding="utf-8")
            self.assertIn("<svg", html_text)
            self.assertIn("RoboSched Evaluation Report", html_text)

            tex = format_latex_table([run_dir])
            self.assertIn(r"\begin{tabular}", tex)
            self.assertIn(r"\bottomrule", tex)

    def test_vecenv_auto_refill_beats_lockstep_and_completes_all(self) -> None:
        class MockVec(VectorizedEnvAdapter):
            def __init__(self) -> None:
                self.num_envs = 8
                self.action_chunk_horizon = 10
                self._rem: dict[int, int] = {}
                self._ok: dict[int, bool] = {}

            def reset_slots(self, slot_indices: list[int], items: list[WorkItemSpec]) -> list[Any]:
                obs = []
                for idx, it in zip(slot_indices, items):
                    # 1 out of 4 episodes hits long timeout (400 steps); 3 out of 4 succeed at 80 steps.
                    is_fail = (it.ordinal % 4) == 0
                    self._ok[idx] = not is_fail
                    self._rem[idx] = 400 if is_fail else 80
                    obs.append({"slot": idx})
                return obs

            def step_slots(self, active_slots: list[int], actions: list[Any]) -> VecStepOutput:
                obs, dones, succs, deltas = [], [], [], []
                for idx in active_slots:
                    self._rem[idx] -= 10
                    done = self._rem[idx] <= 0
                    obs.append({"slot": idx})
                    dones.append(done)
                    succs.append(bool(done and self._ok[idx]))
                    deltas.append(10)
                return VecStepOutput(observations=obs, dones=dones, successes=succs, steps_delta=deltas)

        items = [
            WorkItemSpec(ordinal=i, item_id=f"it-{i}", group_id="g0", payload={}, max_steps=400)
            for i in range(64)
        ]
        q = list(items)
        done_recs: list[dict[str, Any]] = []
        progress_updates: list[dict[str, Any]] = []

        def pull(want: int) -> list[WorkItemSpec]:
            take = q[:want]
            del q[: len(take)]
            return take

        runner = AutoRefillVecEnvRunner(
            env=MockVec(),
            act_batch_fn=lambda obs, its: [0] * len(obs),
            pull_items_fn=pull,
            report_complete_fn=done_recs.append,
            progress_fn=progress_updates.append,
        )
        stats = runner.run_until_drained()
        self.assertEqual(len(done_recs), 64)
        self.assertGreater(len(progress_updates), 5)
        # Lockstep on 3:1 (80 vs 400) has util = (3*80 + 400) / (4*400) = 40%. Auto-refill must beat 80%!
        self.assertGreater(stats["slot_utilization"], 0.80)

    def test_continuous_multi_checkpoint_in_process_savi_prunes_weak_ckpt(self) -> None:
        """Verify live Coordinator + NodeAgents cancel weak checkpoint mid-run via SAVI."""
        items: list[WorkItemSpec] = []
        ordinal = 0
        # Interleave rounds across checkpoints so SAVI collects balanced samples from both early.
        for ep in range(25):
            for ck in ("ckpt_weak", "ckpt_strong"):
                for t in range(4):
                    gid = f"task-{t}"
                    items.append(
                        WorkItemSpec(
                            ordinal=ordinal,
                            item_id=f"{ck}::{gid}-ep-{ep:03d}",
                            group_id=gid,
                            checkpoint_id=ck,
                            payload={"ep": ep},
                            max_steps=400,
                        )
                    )
                    ordinal += 1

        def runner(item: WorkItemSpec, worker_id: int, gpu: str, scratch: Path) -> dict[str, Any]:
            ok = item.checkpoint_id == "ckpt_strong"
            steps = 120 if ok else 400
            time.sleep(0.005)
            return {"success": ok, "steps": steps, "elapsed_s": 0.005}

        backend = PythonFuncBackend(items=items, runner_fn=runner, benchmark="mock_savi", suite="s0")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "savi_live"
            state = CoordinatorState(
                policy="cost_aware_rebalance",
                items=items,
                expected_nodes=2,
                output_dir=out_dir,
                backend=backend,
                pilot_episodes_per_task=1,
                pilot_mode="streaming",
                start_mode="async",
                budget_mode="adaptive-savi",
                savi_alpha=0.05,
                savi_top_k=1,
                savi_min_rounds=3,
                lease_timeout_s=10.0,
            )
            coord_th = threading.Thread(
                target=run_coordinator_server,
                kwargs={"state": state, "host": "127.0.0.1", "port": 0, "shutdown_grace_s": 0.2},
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
                        "gpu_device": "0",
                        "concurrency": 2,
                        "replicas": 1,
                        "cpu_cores": 2,
                        "scratch_dir": out_dir / "nodes" / nid,
                        "poll_interval_s": 0.005,
                        "heartbeat_interval_s": 0.4,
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
            self.assertGreater(summary["pruned_items"], 0)
            self.assertTrue(summary["per_checkpoint"]["ckpt_weak"]["pruned"])
            self.assertFalse(summary["per_checkpoint"]["ckpt_strong"]["pruned"])


if __name__ == "__main__":
    unittest.main()
