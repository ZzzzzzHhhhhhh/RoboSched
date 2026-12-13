"""Safe, Anytime-Valid Inference (SAVI) for Multi-Checkpoint Adaptive Pruning.

Implements two complementary, exact anytime-valid supermartingales for multi-task
embodied evaluation with bounded scores X_{r,g} in [0, 1] (supporting both binary
episode success and continuous fine-grained task progress, aligning with
Waudby-Smith & Ramdas, JRSS-B 2024 and Snyder et al., RSS 2026):

1. Task-Stratified Beta-Binomial Mixture Confidence Sequence (`stratified_kl_mixture_cs`):
   Across G independent tasks in each complete canonical round r, let
   S_r = sum_{g=1}^G X_{r,g} = G * Y_r and suite mean mu_bar = (1/G) * sum_g mu_g.
   By convexity of x -> exp(theta * x) on [0, 1], independence across tasks g = 1..G,
   and AM-GM (generalizing Hoeffding 1956 Theorem 4 to continuous [0, 1] scores):
       E[exp(theta * S_r)] <= prod_{g=1}^G (1 - mu_g + mu_g * exp(theta))
                           <= (1 - mu_bar + mu_bar * exp(theta))^G.
   Integrating over the Jeffreys Beta(1/2, 1/2) mixture yields the exact nonnegative
   supermartingale on N = G * t total stratified observations:
       M_t(m) = B(S + 1/2, N - S + 1/2) / [B(1/2, 1/2) * m^S * (1 - m)^(N - S)].
   Preserves the full G-fold sample size without throwing away within-round information.

2. Exact Pairwise Task-Stratified Product-Betting E-Value (`pairwise_stratified_betting_evalue`):
   Comparing checkpoints A and B on their common canonical rounds r = 1..R, let
   D_{r,g} = X_{r,g}^(A) - X_{r,g}^(B) in [-1, 1]. For any round-predictable bet
   lam_r in [0, c_max] (computed strictly from rounds 1..r-1), under H0: mu_A - mu_B <= margin,
   independence across g = 1..G and AM-GM give:
       E[prod_{g=1}^G (1 + lam_r * (D_{r,g} - margin)) | F_{r-1}]
         = prod_{g=1}^G (1 + lam_r * (mu_{A,g} - mu_{B,g} - margin))
        <= (1 + lam_r * (mu_A - mu_B - margin))^G <= 1.
   This holds even when A and B share identical per-task initial state seeds, cancels
   tied outcomes (D_{r,g} = 0 -> factor 1), and avoids the double-CI union penalty.

3. Canonical Round Indexing (Zero Completion-Order Survivorship Bias):
   Observations are placed into their canonical per-task round index (derived from
   item_id ordering at initialization). Round r enters the martingale only once ALL G
   canonical episodes of round r have terminated, so fast successes from round r+1
   cannot leapfrog in-flight timeouts from round r.

4. Family-Wise Error Control:
   For M >= 2 checkpoints, splitting alpha into alpha_marg = alpha / (2M) across M
   marginal CSs and alpha_pair = alpha / (2M(M-1)) across all ordered pairs guarantees
   via Ville's inequality + union bound that P(ever wrongly pruning a Top-k ckpt) <= alpha.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def empirical_bernstein_cs(
    values: list[float],
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute an exact anytime-valid Hedged-Capital Betting confidence sequence
    for scalar bounded observations X_i in [0, 1] (Waudby-Smith & Ramdas, JRSS-B 2024).

    Valid simultaneously for ALL sample sizes t >= 1 with zero parametric assumptions.

    Returns:
        (mean, lower_bound, upper_bound) clipped to [0.0, 1.0].
    """
    n = len(values)
    if n == 0:
        return 0.5, 0.0, 1.0

    xs = [min(1.0, max(0.0, float(v))) for v in values]
    mean = sum(xs) / n
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0,1)")
    a = float(alpha)
    thresh = math.log(2.0 / a)
    c_cap = 0.75

    dot_lams: list[float] = []
    run_sum = 0.0
    run_sq = 0.0
    for idx, x in enumerate(xs):
        t = idx + 1
        if idx == 0:
            sigma2_hat = 0.08
        else:
            emp_var = max(0.0, (run_sq / idx) - (run_sum / idx) ** 2)
            sigma2_hat = (0.08 + idx * emp_var) / (1.0 + idx)
        denom = max(1e-5, sigma2_hat * t * math.log(1.0 + t))
        dot_lams.append(math.sqrt(2.0 * thresh / denom))
        run_sum += x
        run_sq += x * x

    def log_wealth_plus(m: float) -> float:
        if m <= 1e-9:
            return float("inf") if any(x > 0.0 for x in xs) else 0.0
        cap_m = c_cap / m
        lw = 0.0
        for x, dl in zip(xs, dot_lams):
            lam = dl if dl < cap_m else cap_m
            fac = 1.0 + lam * (x - m)
            if fac <= 1e-12:
                return float("-inf")
            lw += math.log(fac)
        return lw

    def log_wealth_minus(m: float) -> float:
        if m >= 1.0 - 1e-9:
            return float("inf") if any(x < 1.0 for x in xs) else 0.0
        cap_m = c_cap / (1.0 - m)
        lw = 0.0
        for x, dl in zip(xs, dot_lams):
            lam = dl if dl < cap_m else cap_m
            fac = 1.0 - lam * (x - m)
            if fac <= 1e-12:
                return float("-inf")
            lw += math.log(fac)
        return lw

    grid_n = 40
    lo_bound = 0.0
    if log_wealth_plus(0.0) >= thresh:
        left = 0.0
        right = 1.0
        for gi in range(1, grid_n + 1):
            m_g = gi / grid_n
            if log_wealth_plus(m_g) < thresh:
                left = (gi - 1) / grid_n
                right = m_g
                break
        else:
            left = right = 1.0
        for _ in range(16):
            mid = 0.5 * (left + right)
            if log_wealth_plus(mid) >= thresh:
                left = mid
            else:
                right = mid
        lo_bound = right

    hi_bound = 1.0
    if log_wealth_minus(1.0) >= thresh:
        left = 0.0
        right = 1.0
        for gi in range(grid_n - 1, -1, -1):
            m_g = gi / grid_n
            if log_wealth_minus(m_g) < thresh:
                left = m_g
                right = (gi + 1) / grid_n
                break
        else:
            left = right = 0.0
        for _ in range(16):
            mid = 0.5 * (left + right)
            if log_wealth_minus(mid) >= thresh:
                right = mid
            else:
                left = mid
        hi_bound = left

    lo = max(0.0, min(1.0, lo_bound))
    hi = max(0.0, min(1.0, hi_bound))
    if lo > hi:
        lo = min(mean, lo)
        hi = max(mean, hi)
    return mean, lo, hi


def stratified_kl_mixture_cs(
    round_means: list[float],
    *,
    num_groups: int = 1,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Exact anytime-valid confidence sequence for G-task stratified rounds via
    Hoeffding/AM-GM + Beta(1/2, 1/2) Jeffreys-mixture supermartingale.

    Requires conditional independence across groups and a stable conditional
    suite mean across rounds. Allows bounded X_{r,g} in [0, 1]
    (binary success or continuous progress, heterogeneous per-task means).
    """
    t = len(round_means)
    if t == 0:
        return 0.5, 0.0, 1.0

    g = max(1, int(num_groups))
    xs = [min(1.0, max(0.0, float(v))) for v in round_means]
    n_eff = float(g * t)
    s_eff = min(n_eff, max(0.0, sum(xs) * g))
    mean = s_eff / n_eff
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0,1)")
    a = float(alpha)
    thresh = math.log(1.0 / a)
    log_num = _log_beta(s_eff + 0.5, n_eff - s_eff + 0.5) - _log_beta(0.5, 0.5)

    def log_m(m: float) -> float:
        if m <= 0.0:
            return float("inf") if s_eff > 0.0 else 0.0
        if m >= 1.0:
            return float("inf") if s_eff < n_eff else 0.0
        return log_num - (s_eff * math.log(m) + (n_eff - s_eff) * math.log(1.0 - m))

    # log_m(m) is strictly convex in m with global minimum at m = mean.
    lo = 0.0
    if mean > 0.0:
        left, right = 0.0, mean
        for _ in range(40):
            mid = 0.5 * (left + right)
            if log_m(mid) >= thresh:
                left = mid
            else:
                right = mid
        lo = left

    hi = 1.0
    if mean < 1.0:
        left, right = mean, 1.0
        for _ in range(40):
            mid = 0.5 * (left + right)
            if log_m(mid) >= thresh:
                right = mid
            else:
                left = mid
        hi = right

    return mean, max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))


def pairwise_stratified_betting_evalue(
    rounds_a: list[list[float]],
    rounds_b: list[list[float]],
    *,
    alpha_pair: float,
    margin: float = 0.0,
    min_rounds: int = 1,
) -> tuple[bool, float, float]:
    """Exact one-sided anytime-valid e-value testing H0: mu_A - mu_B <= margin
    using canonical G-task paired round differences D_{r,g} = X_{r,g}^A - X_{r,g}^B.

    Returns:
        (rejected, max_log_evalue, log_threshold)
    """
    r_common = min(len(rounds_a), len(rounds_b))
    if not 0 < alpha_pair < 1:
        raise ValueError("alpha_pair must lie in (0,1)")
    a = float(alpha_pair)
    log_thresh = math.log(1.0 / a)
    if r_common < max(1, int(min_rounds)):
        return False, 0.0, log_thresh

    m_shift = max(0.0, float(margin))
    # Cap ensures 1 + lam * (d - margin) >= 0.15 > 0 for every d in [-1, 1].
    lam_cap = 0.85 / (1.0 + m_shift)

    log_w = 0.0
    max_log_w = 0.0
    n_obs = 0
    sum_d = 0.0
    sum_d2 = 0.0
    for r in range(r_common):
        # Strictly F_{r-1}-predictable Kelly bet (computed before observing round r).
        if n_obs == 0:
            lam = min(0.25, lam_cap)
        else:
            mean_d = sum_d / n_obs
            var_d = max(0.05, sum_d2 / n_obs)
            lam = min(lam_cap, mean_d / var_d) if mean_d > 0.0 else 0.0

        row_a = rounds_a[r]
        row_b = rounds_b[r]
        round_n = min(len(row_a), len(row_b))
        for g_idx in range(round_n):
            d_eff = (row_a[g_idx] - row_b[g_idx]) - m_shift
            fac = 1.0 + lam * d_eff
            log_w += math.log(max(1e-12, fac))
            n_obs += 1
            sum_d += d_eff
            sum_d2 += d_eff * d_eff

        if (r + 1) >= min_rounds and log_w > max_log_w:
            max_log_w = log_w

    return (max_log_w >= log_thresh), max_log_w, log_thresh


@dataclass
class CheckpointStats:
    """Live stratified SAVI state for one candidate checkpoint."""

    checkpoint_id: str
    total_items: int
    task_groups: list[str]
    item_round_index: dict[str, int] = field(default_factory=dict)
    item_groups: dict[str, str] = field(default_factory=dict)
    precision_reached: bool = False
    selection_stopped: bool = False
    per_group_slots: dict[str, dict[int, float]] = field(default_factory=dict)
    per_group_scores: dict[str, list[float]] = field(default_factory=dict)
    completed_items: int = 0
    pruned: bool = False
    prune_reason: str | None = None
    pruned_items_saved: int = 0
    mean: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 1.0
    complete_rounds: int = 0

    def record_observation(
        self,
        group_id: str,
        score: float,
        *,
        item_id: str | None = None,
    ) -> None:
        val = float(score)
        if not 0.0 <= val <= 1.0 or group_id not in self.task_groups:
            raise ValueError("invalid group or score outside [0, 1]")
        if item_id is not None and self.item_groups.get(item_id) != group_id:
            raise ValueError(f"unknown or mismatched canonical item {item_id}")
        slots = self.per_group_slots.setdefault(group_id, {})
        if item_id is not None and item_id in self.item_round_index:
            r_idx = self.item_round_index[item_id]
        else:
            r_idx = 0
            while r_idx in slots:
                r_idx += 1
        if r_idx in slots:
            raise ValueError(f"duplicate observation {item_id}")
        slots[r_idx] = val
        # Keep backward-compatible ordered score list up to the highest contiguous prefix.
        seq = self.per_group_scores.setdefault(group_id, [])
        while len(seq) in slots:
            seq.append(slots[len(seq)])
        self.completed_items += 1

    def complete_round_vectors(self) -> list[list[float]]:
        """Return canonical complete round vectors [[X_{r,g} for g in task_groups], ...]
        only across contiguous completed canonical rounds 0..R-1 (zero survivorship bias).
        """
        if not self.task_groups:
            flat = [v for xs in self.per_group_scores.values() for v in xs]
            return [[v] for v in flat]
        r_min = min(len(self.per_group_scores.get(g, ())) for g in self.task_groups)
        if r_min <= 0:
            return []
        return [
            [self.per_group_scores[g][r] for g in self.task_groups]
            for r in range(r_min)
        ]

    def stratified_round_means(self) -> list[float]:
        """Return balanced round-level suite averages across all task groups."""
        vecs = self.complete_round_vectors()
        if not vecs:
            return []
        return [sum(row) / len(row) for row in vecs]

    def update_bounds(self, alpha_each: float) -> None:
        rounds = self.stratified_round_means()
        g_n = max(1, len(self.task_groups))
        if len(rounds) > self.complete_rounds:
            self.complete_rounds = len(rounds)
            mean, lo, hi = stratified_kl_mixture_cs(
                rounds,
                num_groups=g_n,
                alpha=alpha_each,
            )
            self.mean = mean
            # Running intersection preserves exact anytime validity monotonically!
            self.ci_low = max(self.ci_low, lo)
            self.ci_high = min(self.ci_high, hi)
            if self.ci_low > self.ci_high:
                self.ci_low, self.ci_high = lo, hi
        elif self.complete_rounds == 0 and self.completed_items > 0:
            all_vals = [v for slots in self.per_group_slots.values() for v in slots.values()]
            if all_vals:
                self.mean = sum(all_vals) / len(all_vals)
            self.ci_low, self.ci_high = 0.0, 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "completed_items": self.completed_items,
            "total_items": self.total_items,
            "complete_rounds": self.complete_rounds,
            "mean": round(self.mean, 4),
            "ci_low": round(self.ci_low, 4),
            "ci_high": round(self.ci_high, 4),
            "pruned": self.pruned,
            "precision_reached": self.precision_reached,
            "sampling_stopped": self.pruned or self.precision_reached or self.selection_stopped,
            "selection_stopped": self.selection_stopped,
            "prune_reason": self.prune_reason,
            "pruned_items_saved": self.pruned_items_saved,
        }


class CheckpointSAVIController:
    """Anytime-valid multi-checkpoint racing & early-stopping controller.

    Supports two rigorous stopping rules (active only when `--budget-mode adaptive-savi`):
    1. Top-k Dominance Pruning: prune checkpoint c as soon as at least k other checkpoints
       dominate c via EITHER marginal Stratified Beta-Binomial Mixture CS
       (`U_c < L_a - margin`) OR exact Pairwise Task-Stratified Product-Betting E-Value
       (`E_t(a > c) >= 1 / alpha_pair`), with exact FWER <= alpha via union bound.
    2. Target-Precision Early Stopping (optional): stop evaluating checkpoint c once its
       marginal confidence interval half-width (U_c - L_c) / 2 <= target_half_width.
    """

    def __init__(
        self,
        *,
        checkpoint_items: dict[str, list[dict[str, Any]]],
        alpha: float = 0.05,
        top_k: int = 1,
        min_rounds: int = 4,
        margin: float = 0.0,
        target_half_width: float | None = None,
    ) -> None:
        if not 0 < alpha < 1 or not 1 <= top_k <= len(checkpoint_items) or min_rounds < 1:
            raise ValueError("invalid alpha, top_k or minimum round count")
        self.alpha = float(alpha)
        self.top_k = max(1, int(top_k))
        self.min_rounds = max(1, int(min_rounds))
        self.margin = max(0.0, float(margin))
        self.target_half_width = (
            float(target_half_width)
            if target_half_width is not None and target_half_width > 0.0
            else None
        )
        self.stats: dict[str, CheckpointStats] = {}
        for ck_id, items in checkpoint_items.items():
            groups = sorted({str(it["group_id"]) for it in items})
            per_group_counter: dict[str, int] = {}
            round_map: dict[str, int] = {}
            for it in items:
                g = str(it["group_id"])
                iid = str(it["item_id"])
                idx = per_group_counter.get(g, 0)
                if iid in round_map:
                    raise ValueError(f"duplicate ID {iid}")
                round_map[iid] = idx
                per_group_counter[g] = idx + 1
            self.stats[ck_id] = CheckpointStats(
                checkpoint_id=ck_id,
                total_items=len(items),
                task_groups=groups,
                item_round_index=round_map,
                item_groups={str(it["item_id"]): str(it["group_id"]) for it in items},
            )
        m = max(1, len(self.stats))
        if m == 1:
            self.alpha_each = self.alpha
            self.alpha_pair = self.alpha
        else:
            # Exact union-bound split: M marginal CSs + M*(M-1) ordered pairwise e-values <= alpha.
            self.alpha_each = self.alpha / (2.0 * m)
            self.alpha_pair = self.alpha / (2.0 * m * (m - 1))

    def observe(
        self,
        checkpoint_id: str,
        group_id: str,
        score: float,
        *,
        item_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Record one completed episode score and return any newly triggered prune events."""
        st = self.stats.get(checkpoint_id)
        if st is None:
            raise ValueError(f"unknown checkpoint {checkpoint_id}")
        st.record_observation(group_id, score, item_id=item_id)
        old_rounds = st.complete_rounds
        st.update_bounds(self.alpha_each)
        if st.complete_rounds == old_rounds:
            return []
        return self._evaluate_stopping()

    def _evaluate_stopping(self) -> list[dict[str, Any]]:
        newly_pruned: list[dict[str, Any]] = []
        all_stats = list(self.stats.values())
        round_vecs = {s.checkpoint_id: s.complete_round_vectors() for s in all_stats}

        active_count = sum(1 for s in all_stats if not s.pruned)
        for st in all_stats:
            if st.pruned or st.complete_rounds < self.min_rounds:
                continue

            if active_count > self.top_k:
                dominators: list[tuple[str, str]] = []
                vecs_st = round_vecs[st.checkpoint_id]
                for other in all_stats:
                    if other.checkpoint_id == st.checkpoint_id:
                        continue
                    if other.complete_rounds < self.min_rounds:
                        continue
                    # Rule 1a: Marginal Stratified Beta-Binomial CS separation
                    if st.ci_high < (other.ci_low - self.margin):
                        dominators.append(
                            (
                                other.checkpoint_id,
                                f"marginal CS: U={st.ci_high:.4f} < L({other.checkpoint_id})={other.ci_low:.4f}",
                            )
                        )
                        continue
                    # Rule 1b: Exact Pairwise Task-Stratified Product-Betting E-Value
                    if other.task_groups == st.task_groups and st.task_groups:
                        rej, log_e, log_th = pairwise_stratified_betting_evalue(
                            round_vecs[other.checkpoint_id],
                            vecs_st,
                            alpha_pair=self.alpha_pair,
                            margin=self.margin,
                            min_rounds=self.min_rounds,
                        )
                        if rej:
                            dominators.append(
                                (
                                    other.checkpoint_id,
                                    f"paired e-value ({other.checkpoint_id} > {st.checkpoint_id}): "
                                    f"logE={log_e:.2f} >= {log_th:.2f}",
                                )
                            )
                if len(dominators) >= self.top_k:
                    st.pruned = True
                    st.prune_reason = f"dominated (top_k={self.top_k}): {dominators[0][1]}"
                    active_count -= 1
                    newly_pruned.append(st.to_dict())
                    continue

            if (
                self.target_half_width is not None
                and not st.precision_reached
                and ((st.ci_high - st.ci_low) * 0.5) <= self.target_half_width
            ):
                st.precision_reached = True
                st.prune_reason = (
                    f"precision_reached: half_width={(st.ci_high - st.ci_low)*0.5:.4f} "
                    f"<= {self.target_half_width:.4f}"
                )
                newly_pruned.append(st.to_dict())

        return newly_pruned

    def is_pruned(self, checkpoint_id: str) -> bool:
        st = self.stats.get(checkpoint_id)
        return bool(st and st.pruned)

    def record_saved_items(self, checkpoint_id: str, count: int) -> None:
        st = self.stats.get(checkpoint_id)
        if st is not None:
            st.pruned_items_saved += max(0, int(count))

    def summary(self) -> dict[str, Any]:
        retained = sorted(k for k, st in self.stats.items() if not st.pruned)
        return {
            "target": "population_mean",
            "decision": "identified" if len(retained) == self.top_k else "unresolved",
            "retained": retained,
            "eliminated": sorted(k for k, st in self.stats.items() if st.pruned),
            "precision_stopped": sorted(k for k, st in self.stats.items() if st.precision_reached),
            "alpha": self.alpha,
            "alpha_each": round(self.alpha_each, 6),
            "alpha_pair": round(self.alpha_pair, 6),
            "top_k": self.top_k,
            "min_rounds": self.min_rounds,
            "target_half_width": self.target_half_width,
            "total_saved_items": sum(s.pruned_items_saved for s in self.stats.values()),
            "checkpoints": {
                ck: st.to_dict() for ck, st in sorted(self.stats.items())
            },
        }
