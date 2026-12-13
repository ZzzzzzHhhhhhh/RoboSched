"""Decoupled Censored-Bimodal Survival & Batch-Aware Online Cost Estimator.

Models four coupled properties specific to closed-loop embodied-AI evaluation:
1. Censored-bimodal rollout durations: episodes either succeed early around a
   task-specific distribution F_g^succ or fail and run to the hard horizon H_g.
   Passing the success window without terminating causes hazard-rate inversion:
   conditional expected remaining steps E[T - s | T > s] increases toward H_g - s.
2. Nonlinear micro-batched throughput R_m(k): on batched VLA GPUs (e.g. VLM+DiT),
   aggregate throughput drops sharply as active concurrency k falls from K to 1
   in the tail ("tail batch collapse").
3. Hierarchical Empirical Bayes cross-checkpoint transfer: shares bimodal task
   profiles across consecutive checkpoints with fast online adaptation.
4. Scale-invariant online learning of task-switch and checkpoint-switch overheads.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from .types import NodeState


class CostEstimator:
    """Separates hardware-invariant bimodal task cost from batch-dependent node rate."""

    def __init__(
        self,
        *,
        default_task_units: float = 280.0,
        default_horizon: float = 520.0,
        shrinkage_strength: float = 1.5,
        ewma_alpha: float = 0.35,
        risk_beta: float = 0.5,
        prior_task_units: dict[str, float] | None = None,
        prior_task_std: dict[str, float] | None = None,
        prior_task_success_rate: dict[str, float] | None = None,
        prior_task_horizon: dict[str, float] | None = None,
        prior_node_rates: dict[str, float] | None = None,
        prior_switch_overhead_s: float = 0.0,
        prior_checkpoint_switch_s: float = 8.0,
    ) -> None:
        self.default_task_units = max(1.0, float(default_task_units))
        self.default_horizon = max(10.0, float(default_horizon))
        self.shrinkage_strength = max(0.0, float(shrinkage_strength))
        self.ewma_alpha = min(0.95, max(0.05, float(ewma_alpha)))
        self.risk_beta = max(0.0, float(risk_beta))

        self.prior_task_units: dict[str, float] = {
            str(k): max(1.0, float(v)) for k, v in (prior_task_units or {}).items()
        }
        self.prior_task_std: dict[str, float] = {
            str(k): max(0.0, float(v)) for k, v in (prior_task_std or {}).items()
        }
        self.prior_task_success_rate: dict[str, float] = {
            str(k): min(1.0, max(0.0, float(v)))
            for k, v in (prior_task_success_rate or {}).items()
        }
        self.prior_task_horizon: dict[str, float] = {
            str(k): max(1.0, float(v)) for k, v in (prior_task_horizon or {}).items()
        }
        self.prior_node_rates: dict[str, float] = {
            str(k): max(1.0, float(v)) for k, v in (prior_node_rates or {}).items()
        }
        self.est_switch_overhead_s = max(0.0, float(prior_switch_overhead_s))
        self.switch_overhead_samples = 0
        self.est_checkpoint_switch_s = max(0.0, float(prior_checkpoint_switch_s))
        self.checkpoint_switch_samples = 0

        # Pooled per-group samples (used across checkpoints as hierarchical parent prior).
        self.task_unit_samples: dict[str, list[float]] = defaultdict(list)
        self.task_elapsed_samples: dict[str, list[float]] = defaultdict(list)
        self.task_success_steps: dict[str, list[float]] = defaultdict(list)
        self.task_fail_steps: dict[str, list[float]] = defaultdict(list)
        self.task_horizon_obs: dict[str, float] = {}
        self.task_outcomes: dict[str, list[int]] = defaultdict(list)
        self.all_units: list[float] = []
        # O(1) running sums so estimator queries never scan growing sample lists at 50k+ episodes.
        self._all_units_sum: float = 0.0
        self._all_outcomes_sum: int = 0
        self._all_outcomes_cnt: int = 0
        self._task_units_sum: dict[str, float] = defaultdict(float)
        self._task_units_sq: dict[str, float] = defaultdict(float)
        self._task_max_unit: dict[str, float] = {}
        self._task_outcomes_sum: dict[str, int] = defaultdict(int)
        self._task_succ_cnt: dict[str, int] = defaultdict(int)
        self._task_succ_sum: dict[str, float] = defaultdict(float)
        self._task_succ_sq: dict[str, float] = defaultdict(float)
        self._ckpt_units_sum: dict[tuple[str, str], float] = defaultdict(float)
        self._ckpt_outcomes_sum: dict[tuple[str, str], int] = defaultdict(int)
        self._ckpt_succ_cnt: dict[tuple[str, str], int] = defaultdict(int)
        self._ckpt_succ_sum: dict[tuple[str, str], float] = defaultdict(float)
        self._ckpt_succ_sq: dict[tuple[str, str], float] = defaultdict(float)
        self._elapsed_sum: float = 0.0
        self._elapsed_cnt: int = 0

        # Per-(checkpoint_id, group_id) samples for multi-checkpoint continuous sweeps.
        self.ckpt_task_units: dict[tuple[str, str], list[float]] = defaultdict(list)
        self.ckpt_task_success_steps: dict[tuple[str, str], list[float]] = defaultdict(list)
        self.ckpt_task_outcomes: dict[tuple[str, str], list[int]] = defaultdict(list)

        # Sliding window of recent (completed_ts, units, worker_elapsed_s, active_k) per node.
        self.node_recent: dict[str, list[tuple[float, float, float, int]]] = defaultdict(list)

    def init_node(self, node: NodeState) -> None:
        k_eff = node.effective_concurrency()
        if node.node_id in self.prior_node_rates:
            r = max(1.0, float(self.prior_node_rates[node.node_id]))
            node.est_pool_rate = r
            node.est_worker_rate = max(1.0, r / k_eff)
            node.rate_samples = 1
        else:
            node.est_worker_rate = 25.0
            node.est_pool_rate = 25.0 * k_eff
        node.batch_curve_a = node.est_worker_rate
        node.batch_curve_b = 0.08

    def observe_checkpoint_switch(self, switch_elapsed_s: float) -> None:
        val = max(0.0, min(180.0, float(switch_elapsed_s)))
        if self.checkpoint_switch_samples == 0:
            self.est_checkpoint_switch_s = val
        else:
            self.est_checkpoint_switch_s = 0.7 * self.est_checkpoint_switch_s + 0.3 * val
        self.checkpoint_switch_samples += 1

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
        success: bool | None = None,
        max_steps: int | None = None,
        checkpoint_id: str = "default",
        active_concurrency: int | None = None,
    ) -> None:
        eff_units = float(work_units)
        if eff_units <= 0.0:
            eff_units = max(1.0, float(worker_elapsed_s) * 20.0)

        per_ep_units = max(1.0, eff_units / max(1, int(item_expected_results)))
        # Only missing or zero durations need a fallback.
        elapsed = max(1e-6, float(worker_elapsed_s)) if worker_elapsed_s > 0 else 0.05

        self.task_unit_samples[group_id].append(per_ep_units)
        self.task_elapsed_samples[group_id].append(elapsed)
        self.all_units.append(per_ep_units)
        self._all_units_sum += per_ep_units
        self._task_units_sum[group_id] += per_ep_units
        self._task_units_sq[group_id] += per_ep_units * per_ep_units
        if per_ep_units > self._task_max_unit.get(group_id, 0.0):
            self._task_max_unit[group_id] = per_ep_units
        self._elapsed_sum += elapsed
        self._elapsed_cnt += 1
        ck_key = (str(checkpoint_id), group_id)
        self.ckpt_task_units[ck_key].append(per_ep_units)
        self._ckpt_units_sum[ck_key] += per_ep_units

        if max_steps is not None and max_steps > 0:
            self.task_horizon_obs[group_id] = max(
                self.task_horizon_obs.get(group_id, 0.0), float(max_steps)
            )
        if success is not None:
            flag = 1 if bool(success) else 0
            self.task_outcomes[group_id].append(flag)
            self.ckpt_task_outcomes[ck_key].append(flag)
            self._all_outcomes_sum += flag
            self._all_outcomes_cnt += 1
            self._task_outcomes_sum[group_id] += flag
            self._ckpt_outcomes_sum[ck_key] += flag
            if flag == 1:
                self.task_success_steps[group_id].append(per_ep_units)
                self.ckpt_task_success_steps[ck_key].append(per_ep_units)
                self._task_succ_cnt[group_id] += 1
                self._task_succ_sum[group_id] += per_ep_units
                self._task_succ_sq[group_id] += per_ep_units * per_ep_units
                self._ckpt_succ_cnt[ck_key] += 1
                self._ckpt_succ_sum[ck_key] += per_ep_units
                self._ckpt_succ_sq[ck_key] += per_ep_units * per_ep_units
            else:
                self.task_fail_steps[group_id].append(per_ep_units)
                self.task_horizon_obs[group_id] = max(
                    self.task_horizon_obs.get(group_id, 0.0), per_ep_units
                )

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

        obs_k = max(
            1,
            int(
                active_concurrency
                if active_concurrency is not None
                else max(1, len(node.leased_items) + 1)
            ),
        )
        obs_k = min(obs_k, node.effective_concurrency())
        self._update_batch_curve(node, obs_k, obs_worker_rate)

        self.node_recent[node.node_id].append((now_ts, eff_units, elapsed, obs_k))
        if len(self.node_recent[node.node_id]) > 24:
            self.node_recent[node.node_id].pop(0)

        active_span = (
            max(0.1, now_ts - node.active_started_ts)
            if node.active_started_ts is not None
            else 0.1
        )
        k_eff = node.effective_concurrency()
        est_from_workers = node.est_worker_rate * k_eff

        if node.completed_items >= max(3, 2 * k_eff):
            recent = self.node_recent[node.node_id]
            win_k = min(len(recent), max(4, k_eff + 2))
            sub = recent[-win_k:]
            win_span = sub[-1][0] - sub[0][0]
            win_units = sum(u for _, u, _, _ in sub[1:])
            # An instantaneous reporting burst cannot measure steady-state pool rate.
            if win_span < min(0.5, 0.25 * elapsed):
                obs_pool_rate = est_from_workers
            else:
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

    def _update_batch_curve(self, node: NodeState, active_k: int, obs_worker_rate: float) -> None:
        """Fit concave saturation throughput curve R(k) = a*k / (1 + b*(k-1)).

        Single-worker rate at concurrency k is r(k) = R(k)/k = a / (1 + b*(k-1)), so
        1/r(k) = (1/a) + (b/a)*(k-1) is linear in (k-1), enabling closed-form O(K) fit!
        """
        bucket = node.batch_rate_samples.setdefault(active_k, [])
        bucket.append(obs_worker_rate)
        if len(bucket) > 16:
            bucket.pop(0)

        if len(node.batch_rate_samples) < 2:
            # Keep default mild contention slope until >= 2 distinct concurrency levels observed.
            node.batch_curve_a = node.est_worker_rate * (1.0 + node.batch_curve_b * max(0, active_k - 1))
            return

        xs: list[float] = []
        ys: list[float] = []
        for k, vals in node.batch_rate_samples.items():
            mean_r = sum(vals) / len(vals)
            if mean_r > 0.1:
                xs.append(float(k - 1))
                ys.append(1.0 / mean_r)
        if len(xs) < 2:
            return

        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        if denom <= 1e-9:
            return
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
        intercept = my - slope * mx
        if intercept <= 1e-6:
            return
        a_fit = 1.0 / intercept
        b_fit = max(0.0, min(1.5, slope / intercept))
        node.batch_curve_a = max(0.5, a_fit)
        node.batch_curve_b = b_fit

    def predict_pool_rate(self, node: NodeState, active_k: int) -> float:
        """Predict aggregate pool throughput (work units/s) at active concurrency `active_k`."""
        k_max = node.effective_concurrency()
        k = max(1, min(int(active_k), k_max))
        if k == k_max:
            return max(0.5, node.est_pool_rate)
        if node.batch_curve_a is not None and len(node.batch_rate_samples) >= 2:
            pred_k = (node.batch_curve_a * k) / (1.0 + node.batch_curve_b * (k - 1))
            pred_max = (node.batch_curve_a * k_max) / (1.0 + node.batch_curve_b * (k_max - 1))
            if pred_max > 0.1:
                # Anchor smoothly to the live sliding-window est_pool_rate at k_max!
                ratio = pred_k / pred_max
                return max(0.5, node.est_pool_rate * ratio)
        # Fallback analytical concave scaling anchored at est_pool_rate(k_max).
        b = max(0.0, node.batch_curve_b)
        scale_k = k / (1.0 + b * (k - 1))
        scale_max = k_max / (1.0 + b * (k_max - 1))
        return max(0.5, node.est_pool_rate * (scale_k / max(1e-6, scale_max)))

    def predict_worker_rate(self, node: NodeState, active_k: int | None = None) -> float:
        k = active_k if active_k is not None else max(1, len(node.leased_items))
        k = max(1, min(int(k), node.effective_concurrency()))
        return max(0.5, self.predict_pool_rate(node, k) / k)

    def estimate_drain_time_s(
        self,
        node: NodeState,
        remaining_costs: list[float],
        *,
        extra_switch_s: float = 0.0,
    ) -> float:
        """Batch-aware drain time accounting for tail concurrency collapse k = K -> 1.

        Simulates the exact piecewise draining of `remaining_costs` on `node` with
        concurrency K_m = node.effective_concurrency():
        - While >= K_m items remain active, aggregate work drains at R_m(K_m).
        - As the final K_m items complete one by one, active concurrency drops
          K_m -> K_m-1 -> ... -> 1, accurately modeling GPU micro-batch collapse.
        """
        if not remaining_costs:
            return 0.0
        k_max = node.effective_concurrency()
        n = len(remaining_costs)

        # Quick exact formula when only 1 item or k_max == 1.
        if n == 1 or k_max == 1:
            rate1 = self.predict_pool_rate(node, 1)
            return (sum(remaining_costs) / rate1) + max(0.0, extra_switch_s)

        work = sorted(max(1.0, float(c)) for c in remaining_costs)
        return self.drain_from_tail(node, work[:k_max], sum(work[k_max:]), extra_switch_s)

    def drain_from_tail(
        self, node: NodeState, tail_k: list[float], bulk_units: float, extra_switch_s: float,
    ) -> float:
        """Evaluate the same bulk + sorted shortest-K approximation from a prepared tail."""
        k_max = node.effective_concurrency()
        if not tail_k:
            return 0.0
        total_t = (bulk_units / max(0.5, self.predict_pool_rate(node, k_max))
                   if bulk_units else 0.0)
        # Exact stair-step drain over the <= K_m tail items (O(K_m)).
        prev = 0.0
        m = len(tail_k)
        for idx, val in enumerate(tail_k):
            k_cur = m - idx
            delta = val - prev
            if delta > 1e-9:
                per_slot_rate = self.predict_pool_rate(node, k_cur) / k_cur
                total_t += delta / max(0.5, per_slot_rate)
            prev = val

        # Amortize extra task-switch setup latency across active slots.
        return total_t + (max(0.0, extra_switch_s) / m)

    def global_mean_units(self) -> float:
        if self.all_units:
            return self._all_units_sum / len(self.all_units)
        if self.prior_task_units:
            return sum(self.prior_task_units.values()) / len(self.prior_task_units)
        return self.default_task_units

    def global_success_rate(self) -> float:
        if self._all_outcomes_cnt > 0:
            return self._all_outcomes_sum / self._all_outcomes_cnt
        if self.prior_task_success_rate:
            return sum(self.prior_task_success_rate.values()) / len(self.prior_task_success_rate)
        return 0.70

    def task_cost_units(self, group_id: str, checkpoint_id: str = "default") -> float:
        # Hierarchical shrinkage: checkpoint-specific -> pooled across checkpoints -> prior/global.
        pooled_samples = self.task_unit_samples.get(group_id)
        prior = self.prior_task_units.get(group_id)
        if prior is None:
            prior = self.global_mean_units()
        lam = self.shrinkage_strength
        if pooled_samples:
            n_pool = len(pooled_samples)
            pooled_est = (self._task_units_sum[group_id] + lam * prior) / (n_pool + lam)
        else:
            pooled_est = prior

        if checkpoint_id != "default":
            ck_key = (str(checkpoint_id), group_id)
            ck_samples = self.ckpt_task_units.get(ck_key)
            if ck_samples:
                n_ck = len(ck_samples)
                return (self._ckpt_units_sum[ck_key] + lam * pooled_est) / (n_ck + lam)
        return pooled_est

    def task_success_rate(self, group_id: str, checkpoint_id: str = "default") -> float:
        prior_p = self.prior_task_success_rate.get(group_id)
        if prior_p is None:
            prior_p = self.global_success_rate()
        lam_p = max(1.0, self.shrinkage_strength)
        pooled = self.task_outcomes.get(group_id)
        if pooled:
            p_pool = (self._task_outcomes_sum[group_id] + lam_p * prior_p) / (len(pooled) + lam_p)
        else:
            p_pool = prior_p

        if checkpoint_id != "default":
            ck_key = (str(checkpoint_id), group_id)
            ck_out = self.ckpt_task_outcomes.get(ck_key)
            if ck_out:
                return (self._ckpt_outcomes_sum[ck_key] + lam_p * p_pool) / (len(ck_out) + lam_p)
        return p_pool

    def task_horizon(self, group_id: str, max_steps: int | None = None) -> float:
        best = max(
            self.prior_task_horizon.get(group_id, 0.0),
            self.task_horizon_obs.get(group_id, 0.0),
            self._task_max_unit.get(group_id, 0.0),
            float(max_steps) if (max_steps is not None and max_steps > 0) else 0.0,
        )
        if best > 0.0:
            return best
        return max(self.default_horizon, self.task_cost_units(group_id) * 1.4)

    def _success_mode_moments(
        self, group_id: str, checkpoint_id: str = "default"
    ) -> tuple[int, float, float]:
        """Return O(1) (n_succ, mu_succ, std_succ) for the task's success mode."""
        ck_key = (str(checkpoint_id), group_id)
        if checkpoint_id != "default" and self._ckpt_succ_cnt.get(ck_key, 0) > 0:
            n = self._ckpt_succ_cnt[ck_key]
            s1 = self._ckpt_succ_sum[ck_key]
            s2 = self._ckpt_succ_sq[ck_key]
        else:
            n = self._task_succ_cnt.get(group_id, 0)
            s1 = self._task_succ_sum.get(group_id, 0.0)
            s2 = self._task_succ_sq.get(group_id, 0.0)
        if n <= 0:
            return 0, 0.0, 0.0
        mu = s1 / n
        if n >= 2:
            var = max(0.0, (s2 - (s1 * s1) / n) / (n - 1))
            std = max(0.12 * mu, math.sqrt(var))
        else:
            std = max(15.0, 0.25 * mu)
        return n, mu, std

    def timeout_posterior_prob(
        self,
        group_id: str,
        current_step: float,
        *,
        max_steps: int | None = None,
        checkpoint_id: str = "default",
    ) -> float:
        """O(1) posterior probability P(timeout | T > current_step) under censored-bimodal model."""
        s = max(0.0, float(current_step))
        h = self.task_horizon(group_id, max_steps=max_steps)
        if s >= h:
            return 1.0
        p_succ = self.task_success_rate(group_id, checkpoint_id=checkpoint_id)
        p_fail = max(1e-4, 1.0 - p_succ)

        n_s, mu_s, std_s = self._success_mode_moments(group_id, checkpoint_id=checkpoint_id)
        if n_s <= 0:
            s_succ = max(0.01, 1.0 - (s / max(1.0, h)))
        else:
            z = (s - mu_s) / max(1.0, std_s)
            s_succ = max(1e-6, 0.5 * math.erfc(z / math.sqrt(2.0)))

        denom = p_succ * s_succ + p_fail
        return min(1.0, max(0.0, p_fail / max(1e-9, denom)))

    def expected_remaining_units(
        self,
        group_id: str,
        current_step: float,
        *,
        max_steps: int | None = None,
        checkpoint_id: str = "default",
        expected_results: int = 1,
    ) -> float:
        """O(1) censored-bimodal conditional expected remaining work E[T - s | T > s].

        Uses closed-form Inverse Mills Ratio for the truncated success mode blended
        with the point-mass timeout mode at H_g—zero list scanning even at 50k+ episodes.
        """
        s = max(0.0, float(current_step))
        if s <= 0.0:
            return self.task_cost_units(group_id, checkpoint_id=checkpoint_id) * float(
                max(1, expected_results)
            )

        h = self.task_horizon(group_id, max_steps=max_steps)
        rem_timeout = max(1.0, h - s)

        n_s, mu_s, std_s = self._success_mode_moments(group_id, checkpoint_id=checkpoint_id)
        if n_s <= 0 and not self.task_outcomes.get(group_id):
            full_c = self.task_cost_units(group_id, checkpoint_id=checkpoint_id) * float(
                max(1, expected_results)
            )
            return max(1.0, full_c - min(0.8 * full_c, s))

        p_to = self.timeout_posterior_prob(
            group_id, s, max_steps=max_steps, checkpoint_id=checkpoint_id
        )
        p_s_given_alive = 1.0 - p_to

        if n_s > 0:
            z = (s - mu_s) / max(1.0, std_s)
            surv = 0.5 * math.erfc(z / math.sqrt(2.0))
            if surv > 1e-6:
                pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
                rem_succ = (mu_s - s) + std_s * (pdf / surv)
            else:
                rem_succ = max(1.0, 0.5 * std_s)
            rem_succ = min(rem_timeout, max(1.0, rem_succ))
        else:
            rem_succ = max(1.0, 0.5 * rem_timeout)

        per_ep_rem = p_s_given_alive * rem_succ + p_to * rem_timeout
        return max(1.0, per_ep_rem * float(max(1, expected_results)))

    def task_cost_std(self, group_id: str) -> float:
        """O(1) estimated standard deviation of per-episode work units."""
        samples = self.task_unit_samples.get(group_id)
        prior_std = self.prior_task_std.get(group_id, 0.0)
        if not samples or len(samples) < 2:
            return prior_std
        n = len(samples)
        s1 = self._task_units_sum[group_id]
        s2 = self._task_units_sq[group_id]
        var = max(0.0, (s2 - (s1 * s1) / n) / max(1, n - 1))
        obs_std = math.sqrt(var)
        if prior_std > 0.0 and n < 4:
            w = n / 4.0
            return w * obs_std + (1.0 - w) * prior_std
        return obs_std

    def task_priority_score(self, group_id: str, checkpoint_id: str = "default") -> float:
        """Risk-adjusted LPT priority: S_t + beta * sigma_t."""
        return (
            self.task_cost_units(group_id, checkpoint_id=checkpoint_id)
            + self.risk_beta * self.task_cost_std(group_id)
        )

    def task_cost_steps(self, group_id: str) -> float:
        return self.task_cost_units(group_id)

    def item_cost_units(self, item: dict[str, Any]) -> float:
        gid = item["group_id"]
        ck = str(item.get("checkpoint_id", "default"))
        if item.get("cost_hint") is not None and not self.task_unit_samples.get(gid):
            return max(1.0, float(item["cost_hint"]))
        return self.task_cost_units(gid, checkpoint_id=ck) * float(item.get("expected_results", 1))

    def mean_episode_elapsed_s(self) -> float:
        if self._elapsed_cnt <= 0:
            return 0.0
        return self._elapsed_sum / self._elapsed_cnt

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
            "task_success_rate": {g: round(self.task_success_rate(g), 4) for g in groups},
            "task_horizon": {g: round(self.task_horizon(g), 1) for g in groups},
            "est_switch_overhead_s": round(self.est_switch_overhead_s, 3),
            "switch_overhead_samples": self.switch_overhead_samples,
            "est_checkpoint_switch_s": round(self.est_checkpoint_switch_s, 3),
            "node_pool_rate_units_s": {
                nid: round(n.est_pool_rate, 2) for nid, n in sorted(nodes.items())
            },
            "node_worker_rate_units_s": {
                nid: round(n.est_worker_rate, 2) for nid, n in sorted(nodes.items())
            },
            "node_batch_curve": {
                nid: {
                    "a": round(n.batch_curve_a or n.est_worker_rate, 2),
                    "b": round(n.batch_curve_b, 4),
                    "rate_k1": round(self.predict_pool_rate(n, 1), 2),
                    "rate_kmax": round(self.predict_pool_rate(n, n.effective_concurrency()), 2),
                }
                for nid, n in sorted(nodes.items())
            },
        }

    def export_cost_cache(self, *, benchmark: str, suite: str) -> dict[str, Any]:
        groups = sorted(set(self.task_unit_samples) | set(self.prior_task_units))
        return {
            "schema_version": 4,
            "benchmark": benchmark,
            "suite": suite,
            "task_cost_steps": {g: round(self.task_cost_units(g), 2) for g in groups},
            "task_cost_std": {g: round(self.task_cost_std(g), 2) for g in groups},
            "task_success_rate": {g: round(self.task_success_rate(g), 4) for g in groups},
            "task_horizon": {g: round(self.task_horizon(g), 1) for g in groups},
            "est_switch_overhead_s": round(self.est_switch_overhead_s, 3),
            "est_checkpoint_switch_s": round(self.est_checkpoint_switch_s, 3),
        }
