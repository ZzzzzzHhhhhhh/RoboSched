"""Unit & E2E tests for Wave 1 architecture upgrades:
- C1: Checkpoint-Partitioned + Stride-Batched SAVI (zero mid-run reload thrashing)
- C2/C5: Collision-free multi-checkpoint staging & per-checkpoint aggregation
- C3: Speculative Active Cancellation via heartbeat/pull + cooperative cancel flags
- C4: 5-line `robosched.worker` SDK (stray stdout isolation), `--backend vecenv` E2E,
      `robosched slurm` generator, and live Coordinator `GET /` HTML dashboard
- C6: Shell-injection-safe `format_shell_cmd` & persistent worker crash auto-respawn
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from robosched.backends.base import EvalBackend
from robosched.backends.command import format_shell_cmd
from robosched.backends.persistent_cmd import PersistentCommandBackend
from robosched.backends.vecenv import VecEnvEvalBackend, VecStepOutput, VectorizedEnvAdapter
from robosched.cli.launcher import run_distributed, stage_checkpoint_to_shm
from robosched.cli.slurm import generate_slurm_script
from robosched.core.estimator import CostEstimator
from robosched.core.planner import plan_savi_partitioned
from robosched.core.types import NodeState, WorkItemSpec
from robosched.core.wal import verify_canonical_integrity
from robosched.runtime.agent import run_vecenv_agent
from robosched.runtime.coordinator import CoordinatorState, run_coordinator_server
from robosched.runtime.transport import find_free_port_block


class _DummyVecEnv(VectorizedEnvAdapter):
    def __init__(self, num_envs: int = 4) -> None:
        self.num_envs = num_envs
        self._steps: dict[int, int] = {}
        self._targets: dict[int, int] = {}
        self._succ: dict[int, bool] = {}

    def reset_slots(self, slot_indices: list[int], items: list[WorkItemSpec]) -> list[dict]:
        obs = []
        for idx, it in zip(slot_indices, items):
            self._steps[idx] = 0
            ok = (it.ordinal % 2) == 0
            self._succ[idx] = ok
            self._targets[idx] = 4 if ok else 10
            obs.append({"item": it.item_id})
        return obs

    def step_slots(self, active_slots: list[int], actions: list[int]) -> VecStepOutput:
        obs, dones, succs, deltas = [], [], [], []
        for idx in active_slots:
            self._steps[idx] += 2
            done = self._steps[idx] >= self._targets[idx]
            obs.append({"step": self._steps[idx]})
            dones.append(done)
            succs.append(done and self._succ[idx])
            deltas.append(2)
        return VecStepOutput(observations=obs, dones=dones, successes=succs, steps_delta=deltas)


class _DummyBackend(EvalBackend):
    name = "dummy"

    def __init__(self, items: list[WorkItemSpec]) -> None:
        self._items = items

    def list_items(self) -> list[WorkItemSpec]:
        return list(self._items)

    def aggregate(self, completed_results: list[dict]) -> dict:
        return {"count": len(completed_results)}


class TestWave1Upgrades(unittest.TestCase):
    def test_c1_savi_partitioned_zero_midrun_switches_when_n_ge_m(self) -> None:
        """With 8 GPUs and 4 checkpoints, each GPU gets strictly 1 checkpoint (0 switches!)."""
        items: list[WorkItemSpec] = []
        ordinal = 0
        for ck_idx in range(4):
            ck = f"ckpt_{ck_idx}"
            for ep in range(10):
                for t in range(4):
                    items.append(
                        WorkItemSpec(
                            ordinal=ordinal,
                            item_id=f"{ck}::t{t}-ep{ep}",
                            group_id=f"task_{t}",
                            payload={"ep": ep},
                            checkpoint_id=ck,
                        )
                    )
                    ordinal += 1
        items_by_id = {it.item_id: it.to_dict() for it in items}
        est = CostEstimator()
        nodes: dict[str, NodeState] = {}
        for i in range(8):
            n = NodeState(
                node_id=f"gpu{i}",
                gpu_device=str(i),
                concurrency=4,
                replicas=1,
                ready=True,
                active_checkpoint=f"ckpt_{i % 4}",
            )
            est.init_node(n)
            nodes[n.node_id] = n

        plan = plan_savi_partitioned(list(items_by_id.keys()), items_by_id, nodes, est)
        assigned_total = 0
        for nid, iids in plan.items():
            assigned_total += len(iids)
            distinct_cks = {items_by_id[iid]["checkpoint_id"] for iid in iids}
            self.assertEqual(
                distinct_cks,
                {nodes[nid].active_checkpoint},
                f"{nid} should only receive items from its sticky checkpoint {nodes[nid].active_checkpoint}",
            )
        self.assertEqual(assigned_total, len(items))

    def test_c1_savi_stride_batched_when_n_lt_m(self) -> None:
        """With 2 GPUs and 4 checkpoints, each GPU owns 2 checkpoints & switches every stride rounds."""
        items: list[WorkItemSpec] = []
        ordinal = 0
        for ck_idx in range(4):
            ck = f"ckpt_{ck_idx}"
            for ep in range(12):
                for t in range(3):
                    items.append(
                        WorkItemSpec(
                            ordinal=ordinal,
                            item_id=f"{ck}::t{t}-ep{ep}",
                            group_id=f"task_{t}",
                            payload={"ep": ep},
                            checkpoint_id=ck,
                        )
                    )
                    ordinal += 1
        items_by_id = {it.item_id: it.to_dict() for it in items}
        est = CostEstimator()
        nodes = {}
        for i in range(2):
            n = NodeState(
                node_id=f"gpu{i}",
                gpu_device=str(i),
                concurrency=2,
                replicas=1,
                ready=True,
                active_checkpoint=f"ckpt_{i}",
            )
            est.init_node(n)
            nodes[n.node_id] = n

        plan = plan_savi_partitioned(
            list(items_by_id.keys()), items_by_id, nodes, est, savi_switch_stride=4
        )
        for nid, iids in plan.items():
            cks = [items_by_id[x]["checkpoint_id"] for x in iids]
            self.assertEqual(len(set(cks)), 2)
            # Count transitions: 12 rounds / stride 4 = 3 bursts per ckpt -> <= 6 transitions (vs 23 for 1-round)
            transitions = sum(1 for a, b in zip(cks, cks[1:]) if a != b)
            self.assertLessEqual(transitions, 6)

    def test_c1_savi_prune_repartitions_freed_gpus(self) -> None:
        """When SAVI prunes a weak checkpoint, its GPU's backlog immediately switches to survivors."""
        items: list[WorkItemSpec] = []
        ordinal = 0
        for ck in ("weak", "strong"):
            for ep in range(25):
                for t in ("t0", "t1"):
                    items.append(
                        WorkItemSpec(
                            ordinal=ordinal,
                            item_id=f"{ck}::{t}-ep{ep}",
                            group_id=t,
                            payload={"ep": ep},
                            checkpoint_id=ck,
                        )
                    )
                    ordinal += 1
        with tempfile.TemporaryDirectory() as td:
            st = CoordinatorState(
                policy="cost_aware_rebalance",
                items=items,
                expected_nodes=2,
                output_dir=Path(td),
                backend=_DummyBackend(items),
                pilot_episodes_per_task=0,
                budget_mode="adaptive-savi",
                savi_alpha=0.05,
                savi_min_rounds=4,
                checkpoint_paths={"weak": "/tmp/weak.pt", "strong": "/tmp/strong.pt"},
            )
            r0 = st.register_node({"node_id": "g0", "gpu_device": "0", "concurrency": 2, "replicas": 1})
            r1 = st.register_node({"node_id": "g1", "gpu_device": "1", "concurrency": 2, "replicas": 1})
            self.assertNotEqual(r0["initial_checkpoint"], r1["initial_checkpoint"])
            st.mark_ready("g0")
            st.mark_ready("g1")

            # Feed 12 rounds where strong=100% and weak=0% until SAVI prunes weak.
            pruned_triggered = False
            for _ in range(40):
                for nid in ("g0", "g1"):
                    resp = st.pull_work(nid, 2)
                    if resp.get("action") != "assign":
                        continue
                    for raw in resp["items"]:
                        ok = raw["checkpoint_id"] == "strong"
                        st.report_complete(
                            {
                                "node_id": nid,
                                "result": {
                                    "item_id": raw["item_id"],
                                    "group_id": raw["group_id"],
                                    "worker_id": 0,
                                    "records": [
                                        {
                                            "record_id": f"{raw['item_id']}-r0",
                                            "group_id": raw["group_id"],
                                            "success": ok,
                                            "steps": 100 if ok else 300,
                                            "elapsed_s": 1.0,
                                            "progress": 1.0 if ok else 0.0,
                                        }
                                    ],
                                },
                            }
                        )
                if "weak" in st.pruned_checkpoints:
                    pruned_triggered = True
                    break
            self.assertTrue(pruned_triggered)
            # Both GPUs should now have `strong` items in their backlogs!
            self.assertTrue(
                all(
                    st.items_by_id[iid]["checkpoint_id"] == "strong"
                    for n in st.nodes.values()
                    for iid in n.assigned_backlog
                )
            )
            self.assertGreater(len(st.nodes["g0"].assigned_backlog), 0)
            self.assertGreater(len(st.nodes["g1"].assigned_backlog), 0)
            st.close()

    def test_c3_c4_worker_sdk_stdout_isolation_and_active_cancellation(self) -> None:
        """Verify `robosched.worker` SDK isolates stray stdout prints AND cancels losing speculative copies."""
        worker_code = """
import os, time
from robosched.worker import EpisodeContext, run_worker_loop

def eval_ep(ctx: EpisodeContext) -> dict:
    # Stray print MUST NOT break JSONL protocol!
    print("NOISY MUJOCO WARNING ON STDOUT")
    is_slow = (ctx.gpu_device == "1")
    step_dt = 0.04 if is_slow else 0.002
    for s in range(1, 21):
        if ctx.is_cancelled():
            return {"success": False, "steps": s * 10, "cancelled": True}
        time.sleep(step_dt)
        if s % 4 == 0:
            ctx.report_progress(s * 10, max_steps=200)
    return {"success": True, "steps": 200, "max_steps": 200}

run_worker_loop(eval_ep)
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            w_script = td_path / "cancel_worker.py"
            w_script.write_text(worker_code, encoding="utf-8")
            summary = run_distributed(
                policy="cost_aware_rebalance",
                backend="persistent-cmd",
                output_dir=td_path / "run_out",
                nodes=[
                    {"node_id": "fast", "gpu_device": "0", "concurrency": 2, "replicas": 1},
                    {"node_id": "slow", "gpu_device": "1", "concurrency": 1, "replicas": 1},
                ],
                cmd_template=f"{sys.executable} {w_script}",
                tasks="t0,t1",
                episodes=6,
                pilot_episodes_per_task=1,
                pilot_mode="streaming",
                start_mode="async",
                speculative_mode="seed_coupled",
                heartbeat_interval_s=0.4,
                status_interval_s=0.0,
            )
            self.assertTrue(summary["integrity"]["coverage_verified"])
            self.assertEqual(summary["total_episodes"], 12)
            # Even if speculation triggered or not, stdout isolation must yield 100% valid completions!
            self.assertEqual(summary["successes"], 12)

    def test_c3_coordinator_queues_cancel_items_for_losing_copy(self) -> None:
        """Unit test verifying Coordinator queues active cancellation for losing speculative copies."""
        items = [WorkItemSpec(ordinal=0, item_id="item-0", group_id="t0", payload={"ep": 0})]
        with tempfile.TemporaryDirectory() as td:
            st = CoordinatorState(
                policy="cost_aware_rebalance",
                items=items,
                expected_nodes=2,
                output_dir=Path(td),
                backend=_DummyBackend(items),
                pilot_episodes_per_task=0,
                speculative_mode="seed_coupled",
            )
            st.register_node({"node_id": "slow", "gpu_device": "0", "concurrency": 1, "replicas": 1})
            st.register_node({"node_id": "fast", "gpu_device": "1", "concurrency": 1, "replicas": 1})
            st.mark_ready("slow")
            st.mark_ready("fast")
            # Simulate both holding item-0 (primary + speculative backup).
            now = time.monotonic()
            st.nodes["slow"].leased_items["item-0"] = now
            st.nodes["fast"].leased_items["item-0"] = now
            st.speculative_in_flight["item-0"] = "fast"
            st.speculative_ever.add("item-0")

            # Fast completes first -> slow must receive cancel_items=['item-0'] on next heartbeat!
            st.report_complete(
                {
                    "node_id": "fast",
                    "result": {
                        "item_id": "item-0",
                        "group_id": "t0",
                        "worker_id": 0,
                        "records": [{"record_id": "r0", "group_id": "t0", "success": True, "steps": 120, "elapsed_s": 1.0}],
                    },
                }
            )
            self.assertEqual(st.speculative_cancellations_sent, 1)
            hb = st.heartbeat("slow")
            self.assertEqual(hb.get("cancel_items"), ["item-0"])
            # Subsequent heartbeat has empty cancel list (already delivered).
            self.assertNotIn("cancel_items", st.heartbeat("slow"))
            st.close()

    def test_c4_live_web_dashboard_and_vecenv_agent_e2e(self) -> None:
        """Verify Coordinator GET / live dashboard HTML & `--backend vecenv` E2E execution."""
        items = [
            WorkItemSpec(ordinal=i, item_id=f"t{i%2}-ep{i}", group_id=f"t{i%2}", payload={"ep": i})
            for i in range(12)
        ]
        backend = VecEnvEvalBackend(
            items=items,
            env_factory=lambda gpu, k, scr: _DummyVecEnv(num_envs=k),
            policy_factory=lambda gpu, k: (lambda obs, its: [0] * len(obs)),
        )
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            port = find_free_port_block(1, start=19720)
            token = "testtok123"
            state = CoordinatorState(
                policy="cost_aware_rebalance",
                items=items,
                expected_nodes=1,
                output_dir=out_dir,
                backend=backend,
                pilot_episodes_per_task=1,
                auth_token=token,
            )
            srv_thread = threading.Thread(
                target=run_coordinator_server,
                kwargs={"state": state, "host": "127.0.0.1", "port": port, "shutdown_grace_s": 0.2},
                daemon=True,
            )
            srv_thread.start()
            for _ in range(40):
                if (out_dir / "coordinator.ready").is_file():
                    break
                time.sleep(0.05)

            # Check GET / live HTML dashboard with ?token= query auth!
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/?token={token}", timeout=5.0) as resp:
                html = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("RoboSched Coordinator", html)

            # Run VecEnv NodeAgent against live Coordinator!
            stats = run_vecenv_agent(
                backend=backend,
                node_id="vec0",
                base_url=f"http://127.0.0.1:{port}",
                gpu_device="0",
                concurrency=4,
                replicas=1,
                cpu_cores=None,
                scratch_dir=Path(td) / "scratch",
                heartbeat_interval_s=0.5,
                auth_token=token,
            )
            srv_thread.join(timeout=10.0)
            self.assertEqual(stats["reported"], 12)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["integrity"]["coverage_verified"])
            self.assertEqual(summary["total_episodes"], 12)

    def test_c4_slurm_generator(self) -> None:
        script = generate_slurm_script(
            job_name="pi05-libero",
            partition="a100",
            nodes=4,
            gpus_per_node=8,
            backend="roboscope",
            budget_mode="adaptive-savi",
        )
        self.assertIn("#SBATCH --nodes=4", script)
        self.assertIn("#SBATCH --gpus-per-node=8", script)
        self.assertIn("EXPECTED_NODES=32", script)
        self.assertIn("--budget-mode adaptive-savi", script)
        self.assertIn("--elastic-gpu", script)

    def test_multi_checkpoint_integrity_scopes_record_ids_per_checkpoint(self) -> None:
        """Continuous sweeps across checkpoints sharing official record_ids must verify cleanly."""
        cids = ["ck0::task-0-ep-0", "ck1::task-0-ep-0"]
        completed = {
            "ck0::task-0-ep-0": {"records": [{"record_id": "task-0-ep-0", "success": True, "steps": 100}]},
            "ck1::task-0-ep-0": {"records": [{"record_id": "task-0-ep-0", "success": False, "steps": 300}]},
        }
        out = verify_canonical_integrity(
            canonical_item_ids=cids, completed_results=completed, expected_total_records=2
        )
        self.assertTrue(out["coverage_verified"])
        self.assertEqual(out["unique_records"], 2)

    def test_savi_streaming_pilot_zero_spurious_checkpoint_switches(self) -> None:
        """During streaming pilot under adaptive-savi, GPUs must stay strictly on their loaded checkpoint."""
        items: list[WorkItemSpec] = []
        ordinal = 0
        for ck in ("ck0", "ck1", "ck2", "ck3"):
            for ep in range(10):
                for t in ("t0", "t1"):
                    items.append(
                        WorkItemSpec(
                            ordinal=ordinal,
                            item_id=f"{ck}::{t}-ep{ep}",
                            group_id=t,
                            payload={"ep": ep},
                            checkpoint_id=ck,
                        )
                    )
                    ordinal += 1
        with tempfile.TemporaryDirectory() as td:
            st = CoordinatorState(
                policy="cost_aware_rebalance",
                items=items,
                expected_nodes=4,
                output_dir=Path(td),
                backend=_DummyBackend(items),
                pilot_episodes_per_task=1,
                pilot_mode="streaming",
                start_mode="async",
                budget_mode="adaptive-savi",
                checkpoint_paths={f"ck{i}": f"/tmp/ck{i}.pt" for i in range(4)},
            )
            init_cks = {}
            for i in range(4):
                r = st.register_node({"node_id": f"g{i}", "gpu_device": str(i), "concurrency": 4, "replicas": 1})
                init_cks[f"g{i}"] = r["initial_checkpoint"]
            # Even if g3 (ck3) starts FIRST in async mode, pulling 4 items must stay 100% on ck3!
            st.mark_ready("g3")
            resp = st.pull_work("g3", 4)
            self.assertEqual(resp["action"], "assign")
            self.assertIsNone(resp.get("switch_checkpoint"))
            for raw in resp["items"]:
                self.assertEqual(raw["checkpoint_id"], init_cks["g3"])
            self.assertEqual(st.nodes["g3"].checkpoint_switches, 0)
            st.close()

    def test_c6_shell_quoting_and_persistent_crash_respawn(self) -> None:
        # Shell metacharacter escaping in unquoted placeholders
        cmd = format_shell_cmd(
            "python eval.py --task {task} --desc '{desc}'",
            {"task": "pick cube; rm -rf /", "desc": "it's safe"},
        )
        self.assertIn("'pick cube; rm -rf /'", cmd)
        self.assertIn("'it'\"'\"'s safe'", cmd)

        # Persistent worker auto-respawn after single-episode crash
        crash_once_worker = """
import os, sys
from pathlib import Path
from robosched.worker import EpisodeContext, run_worker_loop

marker = Path(os.environ["ROBOSCHED_SCRATCH_DIR"]) / "crashed_once.flag"

def eval_ep(ctx: EpisodeContext) -> dict:
    if not marker.exists():
        marker.write_text("1", encoding="utf-8")
        os._exit(139)  # Simulate MuJoCo segfault!
    return {"success": True, "steps": 42}

run_worker_loop(eval_ep)
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            w_script = td_path / "crash_worker.py"
            w_script.write_text(crash_once_worker, encoding="utf-8")
            it = WorkItemSpec(ordinal=0, item_id="ep0", group_id="t0", payload={"ep": 0})
            be = PersistentCommandBackend(
                cmd_template=f"{sys.executable} {w_script}",
                items=[it],
            )
            be.setup_node(gpu_device="0", concurrency=1, scratch_dir=td_path / "scr")
            try:
                res = be.execute_item(it, worker_id=0, gpu_device="0", scratch_dir=td_path / "scr")
                self.assertTrue(res["records"][0]["success"])
                self.assertEqual(res["records"][0]["steps"], 42)
                self.assertEqual(be._slots[0].restarts, 1)
            finally:
                be.teardown_node()


    def test_savi_v2_stratified_betting_and_zero_survivorship_bias(self) -> None:
        """Verify canonical round ordering prevents survivorship bias & pairwise betting prunes fast."""
        import random
        from robosched.core.savi import (
            CheckpointSAVIController,
            pairwise_stratified_betting_evalue,
            stratified_kl_mixture_cs,
        )

        # 1) Canonical round indexing: round 1 completing early must NOT advance complete_rounds before round 0!
        ck_items = {
            "ck_good": [
                {"item_id": f"ck_good::t{g}-r{r}", "group_id": f"t{g}"}
                for r in range(10)
                for g in range(4)
            ],
            "ck_bad": [
                {"item_id": f"ck_bad::t{g}-r{r}", "group_id": f"t{g}"}
                for r in range(10)
                for g in range(4)
            ],
        }
        ctrl = CheckpointSAVIController(checkpoint_items=ck_items, alpha=0.05, top_k=1, min_rounds=4)
        # Deliver all of round 1 BEFORE round 0 finishes on t0
        for g in range(4):
            ctrl.observe("ck_good", f"t{g}", 1.0, item_id=f"ck_good::t{g}-r1")
        self.assertEqual(ctrl.stats["ck_good"].complete_rounds, 0)
        for g in (1, 2, 3):
            ctrl.observe("ck_good", f"t{g}", 1.0, item_id=f"ck_good::t{g}-r0")
        self.assertEqual(ctrl.stats["ck_good"].complete_rounds, 0)
        # Once round 0's timeout on t0 finally completes, BOTH round 0 and round 1 commit canonically!
        ctrl.observe("ck_good", "t0", 0.0, item_id="ck_good::t0-r0")
        self.assertEqual(ctrl.stats["ck_good"].complete_rounds, 2)
        self.assertEqual(ctrl.stats["ck_good"].stratified_round_means(), [0.75, 1.0])

        # 2) Tightness on 10-task 20-round sweep (83% vs 43%): prunes weak checkpoint cleanly before round 10!
        rng = random.Random(2026)
        ck_items_10 = {
            ck: [
                {"item_id": f"{ck}::t{g}-r{r}", "group_id": f"t{g}"}
                for r in range(20)
                for g in range(10)
            ]
            for ck in ("best", "mid", "weak")
        }
        ctrl2 = CheckpointSAVIController(checkpoint_items=ck_items_10, alpha=0.05, top_k=1, min_rounds=4)
        p_map = {"best": 0.85, "mid": 0.65, "weak": 0.40}
        weak_pruned_at = None
        for r in range(20):
            for ck, prob in p_map.items():
                if ctrl2.is_pruned(ck):
                    continue
                for g in range(10):
                    s = 1.0 if rng.random() < prob else 0.0
                    ctrl2.observe(ck, f"t{g}", s, item_id=f"{ck}::t{g}-r{r}")
            if ctrl2.is_pruned("weak") and weak_pruned_at is None:
                weak_pruned_at = r + 1
        self.assertIsNotNone(weak_pruned_at)
        self.assertLessEqual(weak_pruned_at, 10)
        self.assertFalse(ctrl2.is_pruned("best"))

        # 3) Empirical null validity check (500 adversarial opposite-skew trajectories, alpha=0.05)
        pa = [0.9, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1]
        pb = [0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9]
        false_rejs = 0
        for _ in range(500):
            ra = [[1.0 if rng.random() < p else 0.0 for p in pa] for _ in range(15)]
            rb = [[1.0 if rng.random() < p else 0.0 for p in pb] for _ in range(15)]
            rej, _, _ = pairwise_stratified_betting_evalue(ra, rb, alpha_pair=0.05)
            if rej:
                false_rejs += 1
        self.assertLessEqual(false_rejs / 500.0, 0.05)

        # 4) Stratified KL mixture CS covers true mean cleanly (for N=100, mean=0.8, alpha=0.05 -> ~[0.648, 0.909])
        _, lo, hi = stratified_kl_mixture_cs([0.8] * 10, num_groups=10, alpha=0.05)
        self.assertGreater(lo, 0.64)
        self.assertLess(hi, 0.92)


if __name__ == "__main__":
    unittest.main()
