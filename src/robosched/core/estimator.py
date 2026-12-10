"""Decoupled (task_work_units, variance, node_rate, switch_overhead) online cost estimator."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from .types import NodeState


class CostEstimator:
    """Separates hardware-invariant task work & risk from task-invariant node throughput.

    v0.3 upgrades:
    1. Tracks per-task step variance `sigma_t` alongside Empirical Bayes mean `S_t`,
       supporting risk-adjusted LPT ordering `S_t + beta * sigma_t` so high-variance
       timeout-prone tasks always run first and deterministic short tasks fill the tail.
    2. Damped cold-start rate calibration: suppresses bursty pilot overestimation on
       multi-worker nodes and decays first-episode cold MuJoCo warmup noise quickly.
    3. Scale-invariant online task-switch overhead learning `tau_switch`.
    4. Cross-checkpoint cost_cache transfer preserving both mean and variance priors.
    """

    def __init__(
        self,
        *,
        default_task_units: float = 280.0,
        shrinkage_strength: float = 1.5,
        ewma_alpha: float = 0.35,
        risk_beta: float = 0.5,
        prior_task_units: dict[str, float] | None = None,
        prior_task_std: dict[str, float] | None = None,
        prior_node_rates: dict[str, float] | None = None,
        prior_switch_overhead_s: float = 0.0,
    ) -> None:
        self.default_task_units = max(1.0, float(default_task_units))
        self.shrinkage_strength = max(0.0, float(shrinkage_strength))
        self.ewma_alpha = min(0.95, max(0.05, float(ewma_alpha)))
        self.risk_beta = max(0.0, float(risk_beta))
        self.prior_task_units: dict[str, float] = {
            str(k): max(1.0, float(v)) for k, v in (prior_task_units or {}).items()
        }
        self.prior_task_std: dict[str, float] = {
            str(k): max(0.0, float(v)) for k, v in (prior_task_std or {}).items()
        }
        self.prior_node_rates: dict[str, float] = {
            str(k): max(1.0, float(v)) for k, v in (prior_node_rates or {}).items()
        }
        self.est_switch_overhead_s = max(0.0, float(prior_switch_overhead_s))
        self.switch_overhead_samples = 0

        self.task_unit_samples: dict[str, list[float]] = defaultdict(list)
        self.task_elapsed_samples: dict[str, list[float]] = defaultdict(list)
        self.all_units: list[float] = []
        # Sliding window of recent (completed_ts, units, worker_elapsed_s) per node.
        self.node_recent: dict[str, list[tuple[float, float, float]]] = defaultdict(list)

    def init_node(self, node: NodeState) -> None:
        if node.node_id in self.prior_node_rates:
            r = max(1.0, float(self.prior_node_rates[node.node_id]))
            node.est_pool_rate = r
            node.est_worker_rate = max(1.0, r / node.effective_concurrency())
            node.rate_samples = 1
        else:
            node.est_worker_rate = 25.0
            node.est_pool_rate = 25.0 * node.effective_concurrency()

    def observe_completion(
        self,
        node: NodeState,
        *,
        group_id: str,
        work_units: float,
        worker_elapsed_s: float,
        now_ts: float,
        item_expected_results: int = 1,
        was_task_switch: bool = False,
        update_node_rate: bool = True,
    ) -> None:
        eff_units = float(work_units)
        if eff_units <= 0.0:
            eff_units = max(1.0, float(worker_elapsed_s) * 20.0)

        per_ep_units = max(1.0, eff_units / max(1, int(item_expected_results)))
        elapsed = max(0.05, float(worker_elapsed_s))

        self.task_unit_samples[group_id].append(per_ep_units)
        self.task_elapsed_samples[group_id].append(elapsed)
        self.all_units.append(per_ep_units)

        if not update_node_rate:
            return

        node.completed_steps += int(round(eff_units))
        node.completed_episodes += int(item_expected_results)
        node.completed_items += 1
        node.completed_worker_elapsed_s += elapsed
        node.last_complete_ts = now_ts
        node.last_group_id = group_id
        if group_id not in node.recent_groups:
            node.recent_groups.append(group_id)
            if len(node.recent_groups) > 8:
                node.recent_groups.pop(0)

        # Single-worker observed rate: decay sample 0 quickly (alpha=0.6 for first 3 items)
        # so initial cold MuJoCo startup doesn't depress medium-node rate estimates!
        obs_worker_rate = max(0.5, eff_units / elapsed)
        eff_alpha = 0.60 if node.rate_samples < 3 else self.ewma_alpha

        if not was_task_switch:
            if node.est_warm_worker_rate is None:
                node.est_warm_worker_rate = obs_worker_rate
            else:
                node.est_warm_worker_rate = (
                    (1.0 - eff_alpha) * node.est_warm_worker_rate + eff_alpha * obs_worker_rate
                )
        elif node.est_warm_worker_rate is not None and node.est_warm_worker_rate > 0.5:
            expected_warm_s = eff_units / node.est_warm_worker_rate
            excess_s = max(0.0, min(30.0, elapsed - expected_warm_s))
            if self.switch_overhead_samples == 0:
                self.est_switch_overhead_s = 0.5 * self.est_switch_overhead_s + 0.5 * excess_s
            else:
                self.est_switch_overhead_s = (
                    0.75 * self.est_switch_overhead_s + 0.25 * excess_s
                )
            self.switch_overhead_samples += 1

        if node.rate_samples == 0:
            node.est_worker_rate = obs_worker_rate
        else:
            node.est_worker_rate = (
                (1.0 - eff_alpha) * node.est_worker_rate + eff_alpha * obs_worker_rate
            )

        self.node_recent[node.node_id].append((now_ts, eff_units, elapsed))
        if len(self.node_recent[node.node_id]) > 24:
            self.node_recent[node.node_id].pop(0)

        active_span = (
            max(0.1, now_ts - node.active_started_ts)
            if node.active_started_ts is not None
            else 0.1
        )
        k_eff = node.effective_concurrency()
        est_from_workers = node.est_worker_rate * k_eff

        # Damped cold-start pool calibration:
        # Before a node has completed >= 2*K items, window-span bursts can wildly overestimate
        # multi-worker nodes (e.g. 4 workers finishing within 2s of each other). Use cumulative
        # throughput clamped tightly to [0.5, 1.08] * K * worker_rate during warmup, then switch
        # to responsive sliding window clamped to [0.20, 1.15] * K * worker_rate for drift tracking.
        if node.completed_items >= max(3, 2 * k_eff):
            recent = self.node_recent[node.node_id]
            win_k = min(len(recent), max(4, k_eff + 2))
            sub = recent[-win_k:]
            win_span = max(0.5, sub[-1][0] - sub[0][0])
            win_units = sum(u for _, u, _ in sub[1:])
            obs_pool_rate = max(0.5, win_units / win_span)
            lo = 0.20 * est_from_workers
            hi = 1.15 * est_from_workers
            clamped_pool = min(hi, max(lo, obs_pool_rate))
            node.est_pool_rate = (
                (1.0 - self.ewma_alpha) * node.est_pool_rate
                + self.ewma_alpha * clamped_pool
            )
        elif node.completed_items >= max(2, k_eff):
            cum_rate = max(0.5, float(node.completed_steps) / active_span)
            lo = 0.50 * est_from_workers
            hi = 1.08 * est_from_workers
            node.est_pool_rate = min(hi, max(lo, cum_rate))
        else:
            node.est_pool_rate = est_from_workers

        node.rate_samples += 1

    def global_mean_units(self) -> float:
        if self.all_units:
            return sum(self.all_units) / len(self.all_units)
        if self.prior_task_units:
            return sum(self.prior_task_units.values()) / len(self.prior_task_units)
        return self.default_task_units

    def task_cost_units(self, group_id: str) -> float:
        samples = self.task_unit_samples.get(group_id)
        prior = self.prior_task_units.get(group_id, self.global_mean_units())
        if not samples:
            return prior
        n = len(samples)
        mean_u = sum(samples) / n
        lam = self.shrinkage_strength
        return (n * mean_u + lam * prior) / (n + lam)

    def task_cost_std(self, group_id: str) -> float:
        """Estimated standard deviation of per-episode work units for bimodal timeout risk."""
        samples = self.task_unit_samples.get(group_id)
        prior_std = self.prior_task_std.get(group_id, 0.0)
        if not samples or len(samples) < 2:
            return prior_std
        mean_u = sum(samples) / len(samples)
        var = sum((x - mean_u) ** 2 for x in samples) / max(1, len(samples) - 1)
        obs_std = math.sqrt(max(0.0, var))
        if prior_std > 0.0 and len(samples) < 4:
            w = len(samples) / 4.0
            return w * obs_std + (1.0 - w) * prior_std
        return obs_std

    def task_priority_score(self, group_id: str) -> float:
        """Risk-adjusted LPT priority: S_t + beta * sigma_t.

        Ensures bimodal high-variance tasks (e.g. 50% success / 50% 520-step timeout)
        run strictly earlier than deterministic medium tasks, leaving low-variance short
        tasks to pack the final tail cleanly.
        """
        return self.task_cost_units(group_id) + self.risk_beta * self.task_cost_std(group_id)

    def task_cost_steps(self, group_id: str) -> float:
        return self.task_cost_units(group_id)

    def item_cost_units(self, item: dict[str, Any]) -> float:
        if item.get("cost_hint") is not None and not self.task_unit_samples.get(item["group_id"]):
            return max(1.0, float(item["cost_hint"]))
        return self.task_cost_units(item["group_id"]) * float(item.get("expected_results", 1))

    def mean_episode_elapsed_s(self) -> float:
        total_n = sum(len(xs) for xs in self.task_elapsed_samples.values())
        if total_n == 0:
            return 0.0
        return sum(s for xs in self.task_elapsed_samples.values() for s in xs) / total_n

    def effective_switch_overhead_s(self) -> float:
        if self.switch_overhead_samples < 2 and self.est_switch_overhead_s <= 0.0:
            return 0.0
        mean_ep = self.mean_episode_elapsed_s()
        if mean_ep > 0.0:
            return min(self.est_switch_overhead_s, 0.5 * mean_ep)
        return self.est_switch_overhead_s

    def recommended_block_size(self, base_block_size: int) -> int:
        if self.switch_overhead_samples < 3:
            return max(1, int(base_block_size))
        mean_ep_s = self.mean_episode_elapsed_s()
        if mean_ep_s <= 0.0:
            return max(1, int(base_block_size))
        switch_ratio = self.est_switch_overhead_s / mean_ep_s
        if switch_ratio >= 0.35:
            return max(int(base_block_size), 4)
        if switch_ratio >= 0.20:
            return max(int(base_block_size), 3)
        return max(1, int(base_block_size))

    def snapshot(self, nodes: dict[str, NodeState]) -> dict[str, Any]:
        groups = sorted(set(self.task_unit_samples) | set(self.prior_task_units))
        return {
            "task_cost_units": {g: round(self.task_cost_units(g), 2) for g in groups},
            "task_cost_std": {g: round(self.task_cost_std(g), 2) for g in groups},
            "est_switch_overhead_s": round(self.est_switch_overhead_s, 3),
            "switch_overhead_samples": self.switch_overhead_samples,
            "node_pool_rate_units_s": {
                nid: round(n.est_pool_rate, 2) for nid, n in sorted(nodes.items())
            },
            "node_worker_rate_units_s": {
                nid: round(n.est_worker_rate, 2) for nid, n in sorted(nodes.items())
            },
        }

    def export_cost_cache(self, *, benchmark: str, suite: str) -> dict[str, Any]:
        groups = sorted(set(self.task_unit_samples) | set(self.prior_task_units))
        return {
            "schema_version": 3,
            "benchmark": benchmark,
            "suite": suite,
            "task_cost_steps": {g: round(self.task_cost_units(g), 2) for g in groups},
            "task_cost_std": {g: round(self.task_cost_std(g), 2) for g in groups},
            "est_switch_overhead_s": round(self.est_switch_overhead_s, 3),
        }
