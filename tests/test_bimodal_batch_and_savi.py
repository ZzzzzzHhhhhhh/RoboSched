"""Tests for Censored-Bimodal Survival ERT, Batch-Aware Drain, Unbiased Speculation,
SAVI Anytime-Valid Pruning, and Closed-Loop Shared-GPU Elastic Telemetry.
"""

from __future__ import annotations

import random
import unittest

from robosched.cli.replay import (
    compute_oracle_lower_bound,
    generate_bimodal_workload,
    simulate_continuous_sweep,
    simulate_policy,
    simulate_speculative_bias_audit,
    SimNodeSpec,
)
from robosched.core.estimator import CostEstimator
from robosched.core.planner import (
    estimate_node_ert_s,
    plan_heft,
    select_speculative_tail_backup,
)
from robosched.core.savi import CheckpointSAVIController, empirical_bernstein_cs
from robosched.core.types import NodeState, WorkItemSpec, derive_canonical_seed
from robosched.runtime.telemetry import GPUTelemetryController, SingleGPUReading


class TestBimodalBatchAndSAVI(unittest.TestCase):
    def test_censored_bimodal_survival_hazard_inversion(self) -> None:
        """Crossing the success window without terminating must raise expected remaining steps!"""
        est = CostEstimator(default_horizon=520.0)
        node = NodeState("n0", "0", 4, 1)
        est.init_node(node)

        # Observe bimodal task: 70% succeed around 140 steps, 30% timeout at 520 steps.
        t = 0.0
        for st in (130, 145, 138, 150, 142, 135, 148):
            t += 10.0
            est.observe_completion(
                node,
                group_id="bimodal_task",
                work_units=float(st),
                worker_elapsed_s=10.0,
                now_ts=t,
                success=True,
                max_steps=520,
            )
        for _ in range(3):
            t += 35.0
            est.observe_completion(
                node,
                group_id="bimodal_task",
                work_units=520.0,
                worker_elapsed_s=35.0,
                now_ts=t,
                success=False,
                max_steps=520,
            )

        # At step 0: unconditional mean is ~255 steps.
        rem_0 = est.expected_remaining_units("bimodal_task", 0.0, max_steps=520)
        # At step 220 (well past success window ~140 +/- 10): posterior timeout prob -> ~1.0!
        p_to_220 = est.timeout_posterior_prob("bimodal_task", 220.0, max_steps=520)
        rem_220 = est.expected_remaining_units("bimodal_task", 220.0, max_steps=520)

        self.assertGreater(p_to_220, 0.90)
        # Hazard-rate inversion: at step 220 remaining work (~300 steps to 520) EXCEEDS initial mean (~255)!
        self.assertGreater(rem_220, rem_0)
        self.assertGreater(rem_220, 270.0)

    def test_nonlinear_batch_curve_and_drain_time_models_tail_collapse(self) -> None:
        est = CostEstimator()
        node = NodeState("gpu0", "0", 8, 1)
        est.init_node(node)
        # Simulate micro-batched VLA: at K=1 worker_rate=20 (pool=20), at K=8 worker_rate=14 (pool=112).
        t = 0.0
        for _ in range(6):
            t += 10.0
            est.observe_completion(
                node, group_id="t0", work_units=200.0, worker_elapsed_s=10.0, now_ts=t, active_concurrency=1
            )
        for _ in range(10):
            t += 14.0
            est.observe_completion(
                node, group_id="t0", work_units=200.0, worker_elapsed_s=14.3, now_ts=t, active_concurrency=8
            )
        r1 = est.predict_pool_rate(node, 1)
        r8 = est.predict_pool_rate(node, 8)
        # Aggregate pool rate at K=8 must be substantially higher than at K=1 (batch collapse!).
        self.assertGreater(r8, r1 * 3.0)
        drain_1 = est.estimate_drain_time_s(node, [300.0])
        drain_8 = est.estimate_drain_time_s(node, [300.0] * 8)
        # Running 8 batched episodes should take MUCH less than 8x a single episode!
        self.assertLess(drain_8, drain_1 * 2.5)

    def test_seed_coupled_speculation_blocks_stochastic_and_late_doomed_backups(self) -> None:
        est = CostEstimator(default_horizon=520.0)
        slow = NodeState("slow", "0", 1, 1, est_pool_rate=10.0, est_worker_rate=10.0)
        fast = NodeState("fast", "1", 4, 1, est_pool_rate=80.0, est_worker_rate=20.0)

        # 1. Non-deterministic item MUST be blocked in seed_coupled mode (zero selection bias!).
        nondet = WorkItemSpec(
            ordinal=0, item_id="stoch-0", group_id="g0", payload={}, max_steps=520, deterministic=False
        ).to_dict()
        slow.leased_items = {"stoch-0": 0.0}
        slow.inflight_progress = {"stoch-0": (50, 520)}
        cand = select_speculative_tail_backup(
            "fast",
            {"slow": slow, "fast": fast},
            {"stoch-0": nondet},
            est,
            5.0,
            already_speculated=set(),
            speculative_mode="seed_coupled",
        )
        self.assertIsNone(cand)

        # 2. Deterministic item at late step s=380/520 on slow (140 steps left = 14s) vs fast (2x speed: 520/20 = 26s):
        #    Must REJECT because same-trajectory backup from step 0 is strictly slower!
        det = WorkItemSpec(
            ordinal=1, item_id="det-0", group_id="g0", payload={}, max_steps=520, deterministic=True
        ).to_dict()
        # Feed bimodal samples so horizon=520 is known.
        for s in (140, 150, 520, 520):
            est.observe_completion(
                slow, group_id="g0", work_units=float(s), worker_elapsed_s=float(s) / 10.0,
                now_ts=10.0, success=(s < 500), max_steps=520, update_node_rate=False
            )
        slow.leased_items = {"det-0": 0.0}
        slow.inflight_progress = {"det-0": (380, 520)}
        late_cand = select_speculative_tail_backup(
            "fast",
            {"slow": slow, "fast": fast},
            {"det-0": det},
            est,
            38.0,
            already_speculated=set(),
            speculative_mode="seed_coupled",
        )
        self.assertIsNone(late_cand)

        # 3. Same item early at s=200/520 on slow (320 left -> 32s) vs 3.5x faster node (520/35 = 14.9s):
        #    MUST ACCEPT!
        fast.est_worker_rate = 35.0
        fast.est_pool_rate = 140.0
        slow.inflight_progress = {"det-0": (200, 520)}
        early_cand = select_speculative_tail_backup(
            "fast",
            {"slow": slow, "fast": fast},
            {"det-0": det},
            est,
            20.0,
            already_speculated=set(),
            speculative_mode="seed_coupled",
        )
        self.assertEqual(early_cand, ("slow", "det-0"))

    def test_speculative_selection_bias_audit_proves_zero_bias_for_seed_coupled(self) -> None:
        audit = simulate_speculative_bias_audit(num_trials=3000, seed=123)
        # Naive first-to-finish racing on stochastic policies inflates SR significantly!
        self.assertGreater(audit["unsafe_race_bias"], 0.03)
        # Seed-coupled speculation maintains exact 0.0000 bias!
        self.assertEqual(audit["seed_coupled_bias"], 0.0)

    def test_savi_anytime_valid_coverage_and_checkpoint_pruning(self) -> None:
        # 1. Anytime validity across 150 random Bernoulli(0.65) sequences at alpha=0.05.
        rng = random.Random(7)
        mu_true = 0.65
        violations = 0
        trials = 150
        for _ in range(trials):
            seq = [1.0 if rng.random() < mu_true else 0.0 for _ in range(40)]
            violated = False
            for t in (5, 10, 20, 30, 40):
                _, lo, hi = empirical_bernstein_cs(seq[:t], alpha=0.05)
                if not (lo <= mu_true <= hi):
                    violated = True
                    break
            if violated:
                violations += 1
        # Empirical miscoverage rate must stay well within statistical tolerance of alpha=0.05.
        self.assertLessEqual(violations / trials, 0.08)

        # 2. Multi-checkpoint stratified racing: clearly weak checkpoint gets pruned, best survives!
        ck_items = {
            "ckpt_weak": [{"item_id": f"w-{r}-{g}", "group_id": f"g{g}"} for r in range(30) for g in range(4)],
            "ckpt_best": [{"item_id": f"b-{r}-{g}", "group_id": f"g{g}"} for r in range(30) for g in range(4)],
        }
        ctrl = CheckpointSAVIController(checkpoint_items=ck_items, alpha=0.05, top_k=1, min_rounds=4)
        for r in range(30):
            for g in range(4):
                if not ctrl.is_pruned("ckpt_weak"):
                    ctrl.observe("ckpt_weak", f"g{g}", 1.0 if rng.random() < 0.25 else 0.0)
                if not ctrl.is_pruned("ckpt_best"):
                    ctrl.observe("ckpt_best", f"g{g}", 1.0 if rng.random() < 0.90 else 0.0)
        self.assertTrue(ctrl.is_pruned("ckpt_weak"))
        self.assertFalse(ctrl.is_pruned("ckpt_best"))
        self.assertLess(ctrl.stats["ckpt_weak"].completed_items, 120)

    def test_elastic_gpu_telemetry_hysteresis_throttles_and_recovers(self) -> None:
        readings = [
            SingleGPUReading("0", free_gib=20.0, total_gib=24.0, util_pct=30),  # healthy -> K=8
            SingleGPUReading("0", free_gib=2.5, total_gib=24.0, util_pct=85),   # below reserve (4G) -> throttle to 4
            SingleGPUReading("0", free_gib=0.8, total_gib=24.0, util_pct=96),   # below critical (1.5G) -> paused (0)
            SingleGPUReading("0", free_gib=12.0, total_gib=24.0, util_pct=40),  # unpause (streak=1)
            SingleGPUReading("0", free_gib=14.0, total_gib=24.0, util_pct=35),  # streak=2 -> recover +1
        ]
        idx = [0]

        def fake_probe(_gpu: str) -> SingleGPUReading:
            r = readings[min(idx[0], len(readings) - 1)]
            idx[0] += 1
            return r

        ctrl = GPUTelemetryController(
            gpu_device="0",
            max_concurrency=8,
            reserve_vram_gib=4.0,
            critical_vram_gib=1.5,
            recovery_polls=2,
            probe_fn=fake_probe,
        )
        ctrl.step_once()
        self.assertEqual(ctrl.effective_target_concurrency(), 8)
        ctrl.step_once()
        self.assertEqual(ctrl.effective_target_concurrency(), 4)
        ctrl.step_once()
        self.assertEqual(ctrl.effective_target_concurrency(), 0)  # paused before OOM!
        ctrl.step_once()
        self.assertEqual(ctrl.effective_target_concurrency(), 1)  # unpaused conservatively
        ctrl.step_once()
        self.assertEqual(ctrl.effective_target_concurrency(), 2)  # hysteresis stepped up +1

    def test_heft_and_continuous_sweep_replay(self) -> None:
        items, steps, sucs = generate_bimodal_workload(num_tasks=6, episodes_per_task=12, seed=9)
        specs = [
            SimNodeSpec("n0", 4, 20.0),
            SimNodeSpec("n1", 2, 12.0),
            SimNodeSpec("n2", 1, 6.0),
        ]
        oracle = compute_oracle_lower_bound(steps, specs)
        mod = simulate_policy(policy="modulo", items=items, true_steps=steps, true_success=sucs, node_specs=specs)
        heft = simulate_policy(policy="heft", items=items, true_steps=steps, true_success=sucs, node_specs=specs)
        rs = simulate_policy(
            policy="cost_aware_rebalance", items=items, true_steps=steps, true_success=sucs, node_specs=specs
        )
        self.assertGreater(oracle, 0.0)
        self.assertLess(rs["makespan_s"], mod["makespan_s"])
        self.assertLessEqual(heft["makespan_s"], mod["makespan_s"])

        sw = simulate_continuous_sweep(num_checkpoints=5, num_tasks=10, episodes_per_task=40, seed=42)
        self.assertLess(sw["continuous_exact_s"], sw["serial_modulo_s"])
        self.assertLess(sw["continuous_savi_s"], sw["continuous_exact_s"])
        self.assertGreater(sw["savi_episodes_saved_pct"], 15.0)
        self.assertTrue(sw["true_best_survived"])
        self.assertEqual(derive_canonical_seed("a", "ck1"), derive_canonical_seed("a", "ck1"))


if __name__ == "__main__":
    unittest.main()
