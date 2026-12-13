"""Paired, stratified screening for the winner of a *fixed* binary outcome table.

See docs/finite_screening.md for the randomization assumptions and proof. The order
must be randomized independently of the fixed potential outcomes, even on resume.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
from typing import Any

from robosched.core.savi import CheckpointSAVIController
from robosched.core.types import WorkItemSpec


def paired_order(items: list[WorkItemSpec], seed: int) -> list[WorkItemSpec]:
    """Shuffle trial keys independently within tasks, sharing the draws across checkpoints."""
    tables: dict[str, dict[tuple[str, str], WorkItemSpec]] = {}
    for it in items:
        ck = it.checkpoint_id
        prefix = f"{ck}::"
        if not it.item_id.startswith(prefix) or it.expected_results != 1 or "::" in ck:
            raise ValueError(
                "finite screening needs checkpoint::trial IDs and one result per trial"
            )
        key = (it.group_id, it.item_id[len(prefix) :])
        table = tables.setdefault(ck, {})
        if key in table:
            raise ValueError(f"duplicate paired trial {key}")
        table[key] = it
    if len(tables) < 2:
        raise ValueError("use a continuous sweep with at least two checkpoints")
    reference = next(iter(tables.values()))
    groups: dict[str, list[tuple[str, str]]] = {}
    for key in sorted(reference):
        groups.setdefault(key[0], []).append(key)
    if len({len(v) for v in groups.values()}) != 1:
        raise ValueError("each task must have the same number of trials")
    for table in tables.values():
        if table.keys() != reference.keys():
            raise ValueError("unmatched trial keys")
        for key, it in table.items():
            base = reference[key]
            if (
                it.payload != base.payload
                or it.suite_id != base.suite_id
                or it.max_steps != base.max_steps
                or it.effective_policy_seed() != base.effective_policy_seed()
                or it.effective_env_seed() != base.effective_env_seed()
            ):
                raise ValueError(f"unmatched trial conditions or seeds for {key}")
    rng = random.Random(seed)
    for trials in groups.values():
        rng.shuffle(trials)
    ordered = []
    for table in tables.values():
        for row in zip(*groups.values(), strict=True):
            for key in row:
                ordered.append(replace(table[key], ordinal=len(ordered)))
    return ordered


STAKES = (0.05, 0.15, 0.30, 0.45)


@dataclass
class PairEvidence:
    rounds: int = 0
    cumulative: int = 0
    logs: list[float] = field(default_factory=lambda: [0.0] * len(STAKES))
    peak: float = 0.0

    def advance(self, pos: int, neg: int, tasks: int, trials: int) -> None:
        # Null upper bound on the average of remaining task means, pre-round.
        b = min(1.0, max(-1.0, -self.cumulative / (tasks * (trials - self.rounds))))
        for j, stake in enumerate(STAKES):
            self.logs[j] += (
                pos * math.log1p(stake * (1 - b))
                + neg * math.log1p(stake * (-1 - b))
                + (tasks - pos - neg) * math.log1p(-stake * b)
            )
        self.cumulative += pos - neg
        self.rounds += 1
        hi = max(self.logs)
        wealth = hi + math.log(sum(math.exp(x - hi) for x in self.logs) / len(STAKES))
        self.peak = max(self.peak, wealth)


class FinitePairController(CheckpointSAVIController):
    """Compare complete matched prefixes and optionally exploit exact count bounds."""

    def __init__(
        self,
        *,
        max_flips: int = 0,
        selection_only: bool = False,
        logical_only: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if self.target_half_width is not None or self.margin:
            raise ValueError(
                "fixed-table screening expects no precision stop or margin"
            )
        if (
            type(max_flips) is not int
            or max_flips < 0
            or (max_flips and not logical_only)
        ):
            raise ValueError(
                "a nonnegative flip budget is supported only for finite-logical"
            )
        self.max_flips = max_flips
        self.logical_only = logical_only
        self.selection_only = selection_only
        m = len(self.stats)
        if self.selection_only and self.top_k >= m:
            raise ValueError(
                "selection-only requires top_k smaller than the candidate count"
            )
        if m < 2:
            raise ValueError("need at least two checkpoints")
        self.alpha_pair = self.alpha / (m * (m - 1))
        self.log_threshold = -math.log(self.alpha_pair)
        self.wins = dict.fromkeys(self.stats, 0)
        self.pairs = (
            {}
            if logical_only
            else {
                (a, b): PairEvidence() for a in self.stats for b in self.stats if a != b
            }
        )
        self.witnesses: dict[str, list[dict[str, Any]]] = {}
        self.masks: dict[str, list[int]] = {k: [] for k in self.stats}

    def observe(
        self,
        checkpoint_id: str,
        group_id: str,
        score: float,
        *,
        item_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if item_id is None or score not in (0, 1):
            raise ValueError("binary success and a canonical item ID required")
        st = self.stats[checkpoint_id]
        st.record_observation(group_id, score, item_id=item_id)
        self.wins[checkpoint_id] += int(score)
        st.mean = self.wins[checkpoint_id] / st.completed_items
        st.ci_low = max(0, self.wins[checkpoint_id] - self.max_flips) / st.total_items
        st.ci_high = (
            min(
                st.total_items,
                self.wins[checkpoint_id]
                + st.total_items
                - st.completed_items
                + self.max_flips,
            )
            / st.total_items
        )
        before = st.complete_rounds
        tasks = len(st.task_groups)
        st.complete_rounds = min(
            len(st.per_group_scores.get(g, ())) for g in st.task_groups
        )
        for r in range(before, st.complete_rounds):
            self.masks[checkpoint_id].append(
                sum(
                    int(st.per_group_scores[g][r]) << j
                    for j, g in enumerate(st.task_groups)
                )
            )
        if not self.logical_only and before < st.complete_rounds:
            for other in self.stats:
                if other == checkpoint_id:
                    continue
                for a, b in ((checkpoint_id, other), (other, checkpoint_id)):
                    ev = self.pairs[a, b]
                    while ev.rounds < min(len(self.masks[a]), len(self.masks[b])):
                        left, right = self.masks[a][ev.rounds], self.masks[b][ev.rounds]
                        ev.advance(
                            (left & ~right).bit_count(),
                            (right & ~left).bit_count(),
                            tasks,
                            st.total_items // tasks,
                        )
        return self._evaluate_stopping()

    def _evaluate_stopping(self) -> list[dict[str, Any]]:
        events = []
        active = sum(not st.pruned for st in self.stats.values())
        # Only the k highest lower bounds can be needed as count witnesses.
        leaders = (
            sorted(self.stats, key=self.wins.get, reverse=True)[: self.top_k]
            if self.logical_only
            else self.stats
        )
        for b, st in self.stats.items():
            if st.pruned or active <= self.top_k:
                continue
            witnesses = []
            ceiling = min(
                st.total_items,
                self.wins[b] + st.total_items - st.completed_items + self.max_flips,
            )
            for a in leaders:
                if a == b:
                    continue
                ev = self.pairs.get((a, b))
                floor = max(0, self.wins[a] - self.max_flips)
                if floor > ceiling:
                    witnesses.append(
                        dict(
                            checkpoint=a,
                            rule="count",
                            wins=self.wins[a],
                            floor=floor,
                            ceiling=ceiling,
                        )
                    )
                elif (
                    ev is not None
                    and ev.rounds >= self.min_rounds
                    and ev.peak > self.log_threshold + 1e-10
                ):
                    witnesses.append(
                        dict(
                            checkpoint=a,
                            rule="paired",
                            rounds=ev.rounds,
                            peak_log_e=ev.peak,
                            threshold=self.log_threshold,
                        )
                    )
            if len(witnesses) >= self.top_k:
                self.witnesses[b] = witnesses
                st.pruned = True
                st.prune_reason = "dominated by " + ", ".join(
                    w["checkpoint"] for w in witnesses
                )
                events.append(st.to_dict())
                active -= 1
        if self.selection_only and active == self.top_k:
            for st in self.stats.values():
                if not st.pruned and not st.selection_stopped:
                    st.selection_stopped = True
                    events.append(st.to_dict())
        return events

    def summary(self) -> dict[str, Any]:
        result = super().summary()
        result.update(
            target="fixed_manifest_success_rate",
            selection_only=self.selection_only,
            max_flips=self.max_flips,
            method="count" if self.logical_only else "count_and_betting",
            alpha_each=None,
            alpha_pair=0 if self.logical_only else self.alpha_pair,
            bounds="deterministic completion bounds",
            witnesses=self.witnesses,
        )
        if (
            not self.max_flips
            and result["decision"] == "unresolved"
            and all(
                st.completed_items == st.total_items or st.pruned
                for st in self.stats.values()
            )
        ):
            result["decision"] = "tie_at_cutoff"
        return result
