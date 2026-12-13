"""Rank remaining trials by observed paired failures. Never read a pending label."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from robosched.core.finite import FinitePairController


class FailureFirst:
    """Finish promising references, then seek failures that can certify elimination.

    An incorrect priority prediction changes cost only. All decisions still come
    from the fixed-table controller. Ranking is refreshed once per new checkpoint.
    """

    def __init__(
        self,
        items: dict[str, dict[str, Any]],
        controller: FinitePairController,
        pilot: int,
    ):
        self.items = items
        self.controller = controller
        self.pilot = pilot
        self.started: list[str] = []

    def _ck(self, iid: str) -> str:
        return self.items[iid]["checkpoint_id"]

    def _pilot(self, iid: str) -> bool:
        return self.controller.stats[self._ck(iid)].item_round_index[iid] < self.pilot

    def initial_order(self, ids: list[str]) -> list[str]:
        # Stable, checkpoint-contiguous pilot blocks. Their leases are allowed to drain.
        return sorted(ids, key=lambda iid: not self._pilot(iid))

    def prioritize(
        self, queue: list[str], results: dict[str, dict[str, Any]]
    ) -> str | None:
        if not queue or self._pilot(queue[0]) or self._ck(queue[0]) in self.started:
            return None
        available = dict.fromkeys(
            self._ck(i) for i in queue if self._ck(i) not in self.started
        )
        if not available:
            return None

        def rank(ck: str) -> float:
            st = self.controller.stats[ck]
            return (self.controller.wins[ck] + 1) / (st.completed_items + 2)

        ck = max(available, key=rank)
        self.started.append(ck)
        # Estimates are used only to schedule the next block. Smooth the trial-level
        # failure rate towards the task's historical rate, then normalize by cost.
        group_n, failures, cost = (defaultdict(int) for _ in range(3))
        unit_n, unit_fail = defaultdict(int), defaultdict(int)
        for iid, result in results.items():
            g = self.items[iid]["group_id"]
            unit = iid.split("::", 1)[1]
            record = result["records"][0]
            fail = int(not record["success"])
            group_n[g] += 1
            failures[g] += fail
            cost[g] += max(1, int(record.get("steps", 1)))
            unit_n[unit] += 1
            unit_fail[unit] += fail
        typical = sum(cost.values()) / max(1, len(results)) if results else 1.0

        def priority(iid: str) -> tuple[float, str, int]:
            g = self.items[iid]["group_id"]
            unit = iid.split("::", 1)[1]
            task_rate = (failures[g] + 1) / (group_n[g] + 2)
            risk = (unit_fail[unit] + task_rate) / (unit_n[unit] + 1)
            mean_steps = (cost[g] + typical) / (group_n[g] + 1)
            return -risk / mean_steps, g, self.items[iid]["ordinal"]

        block = [iid for iid in queue if self._ck(iid) == ck]
        tail = [iid for iid in queue if self._ck(iid) != ck]
        queue[:] = sorted(block, key=priority) + tail
        return ck
