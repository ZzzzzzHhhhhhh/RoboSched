"""Unit tests for CostEstimator, switch-cost learning, Min-EFT/LPT, and ERT-guarded stealing."""

from __future__ import annotations

import unittest

from robosched.core.estimator import CostEstimator
from robosched.core.planner import (
    estimate_node_ert_s,
    plan_cost_aware_lpt,
    plan_modulo,
    rebalance_mid_run_blocks,
    select_speculative_tail_backup,
    select_tail_steal,
)
from robosched.core.types import NodeState


class TestPlannerAndEstimator(unittest.TestCase):
    def _make_items(self, num_tasks: int = 10, episodes: int = 4) -> tuple[list[str], dict[str, dict]]:
        ids = []
        by_id = {}
        ordinal = 0
        for ep in range(episodes):
            for t in range(num_tasks):
                gid = f"task-{t:04d}"
                iid = f"{gid}-ep-{ep:04d}"
                ids.append(iid)
                by_id[iid] = {
                    "ordinal": ordinal,
                    "item_id": iid,
                    "group_id": gid,
                    "payload": {"t": t, "ep": ep},
                    "expected_results": 1,
                }
                ordinal += 1
        return ids, by_id

    def test_modulo_gcd_skew_vs_cost_aware_balance(self) -> None:
        item_ids, by_id = self._make_items(num_tasks=10, episodes=4)
        # 4 homogeneous nodes: gcd(10, 4) = 2 -> modulo locks even tasks onto node0/node2!
        mod = plan_modulo(item_ids, ["node0", "node1", "node2", "node3"])
        even_groups = {f"task-{t:04d}" for t in range(0, 10, 2)}
        node0_groups = {by_id[iid]["group_id"] for iid in mod["node0"]}
        self.assertTrue(node0_groups.issubset(even_groups))

        # Cost-aware balances skewed even/odd costs across all 4 nodes.
        prior = {f"task-{t:04d}": (480.0 if t % 2 == 0 else 180.0) for t in range(10)}
        est = CostEstimator(prior_task_units=prior, prior_switch_overhead_s=0.0)
        nodes = {f"node{i}": NodeState(f"node{i}", str(i), 2, 1) for i in range(4)}
        for n in nodes.values():
            n.est_pool_rate = 24.0
            n.est_worker_rate = 12.0

        ca = plan_cost_aware_lpt(item_ids, by_id, nodes, est, block_size=2)
        loads = [sum(est.item_cost_units(by_id[iid]) for iid in ca[nid]) for nid in sorted(nodes)]
        self.assertLess(max(loads) / min(loads), 1.12, f"loads imbalanced: {loads}")

    def test_online_switch_overhead_learning_and_adaptive_blocks(self) -> None:
        est = CostEstimator(prior_switch_overhead_s=0.5)
        n = NodeState("node0", "0", 2, 1)
        est.init_node(n)
        t = 0.0
        # 4 warm completions: 200 steps in 10.0s -> warm rate = 20 steps/s.
        for _ in range(4):
            t += 10.0
            est.observe_completion(
                n, group_id="task-0000", work_units=200.0, worker_elapsed_s=10.0,
                now_ts=t, was_task_switch=False,
            )
        # 5 cold switches taking 18.0s for 200 steps -> excess switch overhead ~8.0s (>35% of ep)!
        for i in range(5):
            t += 18.0
            est.observe_completion(
                n, group_id=f"task-{i+1:04d}", work_units=200.0, worker_elapsed_s=18.0,
                now_ts=t, was_task_switch=True,
            )
        self.assertGreater(est.est_switch_overhead_s, 4.0)
        self.assertGreaterEqual(est.recommended_block_size(2), 3)

    def test_ert_guard_blocks_slow_node_inversion_and_allows_fast_steal(self) -> None:
        _, by_id = self._make_items(num_tasks=4, episodes=3)
        est = CostEstimator(
            prior_task_units={"task-0000": 500.0, "task-0001": 450.0, "task-0002": 200.0, "task-0003": 200.0},
            prior_switch_overhead_s=1.5,
        )
        fast = NodeState("fast", "0", 4, 2, est_pool_rate=48.0, est_worker_rate=12.0)
        slow = NodeState("slow", "1", 1, 1, est_pool_rate=8.0, est_worker_rate=8.0)

        # Case 1: slow is idle, fast has 2 heavy items left -> fast ERT ~ 950/48=19.8s, single=41.7s.
        # If slow steals 500-step item, slow takes 500/8 + 1.5 = 64s -> strictly worse! Must reject!
        fast.assigned_backlog = ["task-0000-ep-0000", "task-0001-ep-0000"]
        slow.assigned_backlog = []
        steal_from_fast = select_tail_steal("slow", {"fast": fast, "slow": slow}, by_id, est, 100.0)
        self.assertIsNone(steal_from_fast)

        # Case 2: fast is idle, slow has 2 items left -> fast MUST steal from slow!
        fast.assigned_backlog = []
        slow.assigned_backlog = ["task-0000-ep-0000", "task-0002-ep-0000"]
        steal_from_slow = select_tail_steal("fast", {"fast": fast, "slow": slow}, by_id, est, 100.0)
        self.assertIsNotNone(steal_from_slow)
        victim_id, iid = steal_from_slow  # type: ignore[misc]
        self.assertEqual(victim_id, "slow")
        self.assertIn(iid, slow.assigned_backlog)
        # Verify ERT strictly improved.
        before = max(
            estimate_node_ert_s(fast, by_id, est, 100.0),
            estimate_node_ert_s(slow, by_id, est, 100.0),
        )
        after = max(
            estimate_node_ert_s(fast, by_id, est, 100.0, add_item_id=iid, extra_switch_s=1.5),
            estimate_node_ert_s(slow, by_id, est, 100.0, remove_item_id=iid),
        )
        self.assertLess(after, before - 0.5)

    def test_variance_aware_priority_and_mid_run_block_rebalance_and_speculative_tail(self) -> None:
        _, by_id = self._make_items(num_tasks=4, episodes=4)
        est = CostEstimator(
            prior_task_units={"task-0000": 300.0, "task-0001": 300.0, "task-0002": 200.0, "task-0003": 180.0},
            prior_task_std={"task-0000": 150.0, "task-0001": 10.0, "task-0002": 10.0, "task-0003": 5.0},
            risk_beta=0.5,
        )
        # Same mean (300), but task-0000 has high variance (150) -> strictly higher priority!
        self.assertGreater(est.task_priority_score("task-0000"), est.task_priority_score("task-0001"))

        # Mid-run block rebalancing: overloaded slow node0 hands off a contiguous same-task block to fast node1!
        node0 = NodeState("node0", "0", 1, 1, est_pool_rate=10.0, est_worker_rate=10.0)
        node1 = NodeState("node1", "1", 4, 2, est_pool_rate=48.0, est_worker_rate=12.0)
        node0.assigned_backlog = [
            "task-0000-ep-0000", "task-0000-ep-0001",
            "task-0002-ep-0000", "task-0002-ep-0001", "task-0002-ep-0002",
        ]
        node1.assigned_backlog = ["task-0003-ep-0000"]
        moves = rebalance_mid_run_blocks({"node0": node0, "node1": node1}, by_id, est, 50.0)
        self.assertGreaterEqual(len(moves), 1)
        self.assertEqual(moves[0]["donor"], "node0")
        self.assertEqual(moves[0]["receiver"], "node1")
        self.assertGreaterEqual(moves[0]["count"], 2)  # Contiguous multi-item block moved!

        # Speculative tail backup: 0 backlog left, slow node running lagging 300-unit item at 5 u/s (60s),
        # idle fast node at 20 u/s (15s) -> speculative backup triggers!
        node0.assigned_backlog = []
        node1.assigned_backlog = []
        node0.est_worker_rate = 5.0
        node0.leased_items = {"task-0000-ep-0000": 45.0}  # 5s elapsed, 55s remaining!
        node1.est_worker_rate = 20.0
        node1.leased_items = {}
        spec = select_speculative_tail_backup(
            "node1", {"node0": node0, "node1": node1}, by_id, est, 50.0, already_speculated=set()
        )
        self.assertIsNotNone(spec)
        self.assertEqual(spec, ("node0", "task-0000-ep-0000"))


if __name__ == "__main__":
    unittest.main()
