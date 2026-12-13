"""Closed-loop trace replay with the actual Coordinator and a virtual step clock."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from robosched.backends.base import EvalBackend
from robosched.core.service import Job, Service
from robosched.core.types import WorkItemSpec
from robosched.runtime.coordinator import CoordinatorState


class _TraceBackend(EvalBackend):
    def __init__(self, items: list[WorkItemSpec]):
        self.items = items

    def list_items(self):
        return self.items

    def aggregate(self, completed_results):
        return {}


def replay_coordinated(
    items: list[WorkItemSpec],
    steps: dict[str, int],
    success: dict[str, bool],
    specs: list[Any],
    *,
    budget_mode: str,
    policy: str = "cost_aware_rebalance",
    checkpoint_reload_s: float = 6.0,
    switch_s: float = 0.0,
    alpha: float = 0.05,
    top_k: int = 1,
    min_rounds: int = 4,
    seed: int = 42,
    pilot: int = 0,
    selection_only: bool = False,
    max_flips: int = 0,
) -> dict[str, Any]:
    """Read durations at launch and outcomes only after completion.

    Nodes register before a common start barrier. A change of weights drains
    the node, pays one reload and blocks the whole pool until the load finishes.
    Unstarted work can be pruned. All leases, including pending switches, drain.
    """
    pool = Service(specs)
    slots = {s.node_id: list(range(s.concurrency)) for s in specs}
    last: dict[tuple[str, int], str] = {}
    pending: dict[str, list[dict[str, Any]]] = {}
    ready = dict.fromkeys(slots, 0.0)
    pool.now = max(s.startup_delay_s for s in specs)
    drained = 0
    with TemporaryDirectory() as root:
        state = CoordinatorState(
            policy=policy,
            items=items,
            backend=_TraceBackend(items),
            expected_nodes=len(specs),
            output_dir=Path(root),
            budget_mode=budget_mode,
            savi_alpha=alpha,
            selection_only=selection_only,
            max_flips=max_flips,
            savi_top_k=top_k,
            savi_min_rounds=min_rounds,
            savi_seed=seed,
            pilot_episodes_per_task=pilot,
            long_poll_s=0,
            speculative_mode="off",
            clock=lambda: pool.now + 1.0,
        )
        try:
            for s in specs:
                state.register_node(
                    dict(
                        node_id=s.node_id,
                        gpu_device=s.node_id,
                        concurrency=s.concurrency,
                        replicas=1,
                    )
                )
            for s in specs:
                state.mark_ready(s.node_id)
            while state.phase != "complete":
                for nid, free in slots.items():
                    if not free:
                        continue
                    if nid not in pending:
                        resp = state.pull_work(nid, len(free))
                        if resp["action"] != "assign":
                            continue
                        batch = resp["items"]
                        if len({it["checkpoint_id"] for it in batch}) != 1:
                            raise RuntimeError("mixed checkpoint batch")
                        if resp.get("switch_checkpoint"):
                            pending[nid] = batch
                    if nid in pending:
                        if nid in pool.running:
                            continue
                        batch = pending.pop(nid)
                        ready[nid] = pool.now + checkpoint_reload_s
                    for it in batch:
                        wid = free.pop(0)
                        key = nid, wid
                        group = it["group_id"]
                        overhead = switch_s if key in last and last[key] != group else 0
                        last[key] = group
                        iid = it["item_id"]
                        pool.add(
                            Job(
                                nid,
                                wid,
                                iid,
                                pool.now,
                                max(pool.now, ready[nid]) + overhead,
                                float(steps[iid]),
                            )
                        )
                for job, _ in pool.advance():
                    iid = job.item
                    item = state.items_by_id[iid]
                    if item["checkpoint_id"] in state.pruned_checkpoints:
                        drained += 1
                    slots[job.node].append(job.worker)
                    state.report_complete(
                        {
                            "node_id": job.node,
                            "result": dict(
                                item_id=iid,
                                group_id=item["group_id"],
                                worker_id=job.worker,
                                checkpoint_id=item["checkpoint_id"],
                                records=[
                                    dict(
                                        record_id=iid,
                                        success=bool(success[iid]),
                                        steps=steps[iid],
                                        elapsed_s=pool.now - job.start,
                                    )
                                ],
                            ),
                        }
                    )
                for nid, jobs in pool.running.items():
                    for iid, job in jobs.items():
                        state.nodes[nid].inflight_progress[iid] = (
                            int(steps[iid] - job.remaining),
                            state.items_by_id[iid].get("max_steps"),
                        )
            return dict(
                makespan_s=pool.now,
                completed=len(state.completed_results),
                completed_ids=list(state.completed_results),
                drained=drained,
                switches=sum(n.checkpoint_switches for n in state.nodes.values()),
                screening=state.savi.summary() if state.savi else None,
                work=sum(steps[iid] for iid in state.completed_results),
            )
        finally:
            state.close()
