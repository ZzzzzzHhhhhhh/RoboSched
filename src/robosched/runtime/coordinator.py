"""Lightweight HTTP/JSON Coordinator for RoboSched v0.3.

Supports:
- 6 scheduling policies (`modulo`, `speed_weighted`, `cost_aware_static`,
  `central_fifo`, `central_lpt`, `cost_aware_rebalance`)
- Non-blocking Streaming Pilot (default) + Blocking Pilot (ablation)
- Asynchronous Zero-Barrier Node Start (`--start-mode async`) + Barrier Start (`barrier`)
- Proactive Mid-Run Block Rebalancing (transfers contiguous same-task blocks before tail!)
- Optional Speculative Tail Backup Execution (`--speculative-tail`)
- Asynchronous group-commit WAL (`completed.jsonl`) + `--resume` crash recovery
- Condition-variable long-polling `/pull` for sub-millisecond wakeup and low RPC overhead
- Heartbeat + lease expiry fault recovery, dynamic mid-run join, and graceful `/drain`
"""

from __future__ import annotations

import json
import statistics
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from robosched.backends.base import EvalBackend
from robosched.core.estimator import CostEstimator
from robosched.core.planner import (
    POLICIES,
    estimate_node_ert_s,
    plan_cost_aware_lpt,
    plan_modulo,
    plan_speed_weighted,
    rebalance_mid_run_blocks,
    select_speculative_tail_backup,
    select_tail_steal,
)
from robosched.core.types import NodeState, NodeStatus, WorkItemSpec, WorkOutcome
from robosched.core.wal import CompletionWAL, verify_canonical_integrity


class CoordinatorState:
    """Thread-safe state machine driving distributed embodied evaluation."""

    def __init__(
        self,
        *,
        policy: str,
        items: list[WorkItemSpec],
        expected_nodes: int,
        output_dir: Path,
        backend: EvalBackend,
        pilot_episodes_per_task: int = 1,
        pilot_mode: str = "streaming",
        start_mode: str = "barrier",
        cost_cache_path: Path | None = None,
        min_steal_gain_s: float = 0.5,
        locality_block_size: int = 2,
        rebalance_interval_s: float = 15.0,
        speculative_tail: bool = False,
        lease_timeout_s: float = 60.0,
        long_poll_s: float = 0.35,
        resume: bool = False,
        auth_token: str | None = None,
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")
        if pilot_mode not in ("streaming", "blocking"):
            raise ValueError(f"unknown pilot_mode {pilot_mode!r}; expected streaming or blocking")
        if start_mode not in ("barrier", "async"):
            raise ValueError(f"unknown start_mode {start_mode!r}; expected barrier or async")

        self.policy = policy
        self.pilot_mode = pilot_mode
        self.start_mode = start_mode
        self.expected_nodes = max(1, int(expected_nodes))
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.pilot_episodes_per_task = max(0, int(pilot_episodes_per_task))
        self.min_steal_gain_s = float(min_steal_gain_s)
        self.locality_block_size = max(1, int(locality_block_size))
        self.rebalance_interval_s = max(0.0, float(rebalance_interval_s))
        self.speculative_tail = bool(speculative_tail)
        self.lease_timeout_s = max(0.0, float(lease_timeout_s))
        self.long_poll_s = max(0.0, float(long_poll_s))
        self.resume = bool(resume)
        self.auth_token = auth_token

        self.lock = threading.RLock()
        self.work_cv = threading.Condition(self.lock)
        self.done_event = threading.Event()
        self.created_ts = time.monotonic()

        self.canonical_item_ids: list[str] = [it.item_id for it in items]
        self.items_by_id: dict[str, dict[str, Any]] = {it.item_id: it.to_dict() for it in items}
        self.total_records: int = sum(int(it.expected_results) for it in items)

        (self.output_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "benchmark": self.backend.benchmark,
                    "suite": self.backend.suite,
                    "total_items": len(self.canonical_item_ids),
                    "total_records": self.total_records,
                    "items": [self.items_by_id[iid] for iid in self.canonical_item_ids],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # Load optional historical cost cache (supports schema v2 and v3 with task_cost_std).
        prior_task_units: dict[str, float] = {}
        prior_task_std: dict[str, float] = {}
        prior_switch_s = 0.0
        self.used_cost_cache = False
        if cost_cache_path and Path(cost_cache_path).is_file():
            cache = json.loads(Path(cost_cache_path).read_text(encoding="utf-8"))
            raw_tasks = cache.get("task_cost_steps") or cache.get("task_cost_units") or {}
            prior_task_units = {str(k): float(v) for k, v in raw_tasks.items()}
            raw_std = cache.get("task_cost_std") or {}
            prior_task_std = {str(k): float(v) for k, v in raw_std.items()}
            if cache.get("est_switch_overhead_s") is not None:
                prior_switch_s = float(cache["est_switch_overhead_s"])
            self.used_cost_cache = bool(prior_task_units)

        self.estimator = CostEstimator(
            prior_task_units=prior_task_units,
            prior_task_std=prior_task_std,
            prior_switch_overhead_s=prior_switch_s,
        )

        # Asynchronous group-commit WAL (zero fsync blocking inside self.lock!).
        self.wal = CompletionWAL(self.output_dir / "completed.jsonl", async_commit=True)
        self.completed_results: dict[str, dict[str, Any]] = {}
        self.item_owner: dict[str, str] = {}
        self.item_source: dict[str, str] = {}
        self.resumed_items_count = 0

        if self.resume:
            wal_entries = self.wal.load_existing()
            for iid, entry in wal_entries.items():
                if iid not in self.items_by_id:
                    continue
                res = entry["result"]
                self.completed_results[iid] = res
                self.item_owner[iid] = str(entry.get("node_id", "resumed"))
                self.item_source[iid] = "resumed_wal"
                outcome = WorkOutcome.from_raw(res)
                dummy = NodeState(node_id="wal", gpu_device="wal", concurrency=1, replicas=1)
                self.estimator.observe_completion(
                    dummy,
                    group_id=outcome.group_id,
                    work_units=float(outcome.total_steps),
                    worker_elapsed_s=max(0.05, outcome.total_elapsed_s),
                    now_ts=0.0,
                    item_expected_results=max(1, len(outcome.records)),
                    update_node_rate=False,
                )
            self.resumed_items_count = len(self.completed_results)

        self.nodes: dict[str, NodeState] = {}
        self.phase: str = "waiting_ready"
        self.pilot_queue: list[str] = []
        self.pilot_item_ids: set[str] = set()
        self.provisional_queue: list[str] = []
        self.central_queue: list[str] = []

        self.eval_start_ts: float | None = None
        self.pilot_start_ts: float | None = None
        self.pilot_end_ts: float | None = None
        self.eval_end_ts: float | None = None
        self.last_rebalance_ts: float = 0.0

        self.steal_events: list[dict[str, Any]] = []
        self.mid_run_rebalance_events: list[dict[str, Any]] = []
        self.fault_events: list[dict[str, Any]] = []
        self.speculative_in_flight: dict[str, str] = {}  # item_id -> backup_node_id
        self.speculative_launches = 0
        self.speculative_wins = 0
        self.pilot_stream_assigned = 0
        self.rpc_count = 0
        self.rpc_durations_ms: list[float] = []
        self.timeline_path = self.output_dir / "timeline.jsonl"
        self.final_summary: dict[str, Any] | None = None

        if len(self.completed_results) == len(self.canonical_item_ids):
            now = time.monotonic()
            self.eval_start_ts = now
            self.eval_end_ts = now
            self.phase = "complete"
            self._finalize_locked()
            self.done_event.set()

    def _rel_t(self, ts: float | None = None) -> float:
        now = time.monotonic() if ts is None else ts
        if self.eval_start_ts is None:
            return 0.0
        return round(max(0.0, now - self.eval_start_ts), 4)

    def _log(self, event: dict[str, Any], ts: float | None = None) -> None:
        rec = dict(event)
        rec["t_s"] = self._rel_t(ts)
        with self.timeline_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")

    def _needs_pilot(self) -> bool:
        if self.pilot_episodes_per_task <= 0:
            return False
        if self.policy in ("modulo", "central_fifo"):
            return False
        if self.used_cost_cache and self.policy in ("cost_aware_rebalance", "central_lpt"):
            return False
        return True

    def _is_static_policy(self) -> bool:
        return self.policy in ("modulo", "speed_weighted", "cost_aware_static")

    def _remaining_unstarted_canonical_locked(self) -> list[str]:
        leased_all: set[str] = set()
        for n in self.nodes.values():
            if n.status != NodeStatus.DEAD:
                leased_all.update(n.leased_items.keys())
        return [
            iid
            for iid in self.canonical_item_ids
            if iid not in self.completed_results and iid not in leased_all
        ]

    def _start_evaluation_locked(self) -> None:
        now = time.monotonic()
        self.eval_start_ts = now
        self.last_rebalance_ts = now
        for n in self.nodes.values():
            if n.ready:
                n.active_started_ts = now
            n.last_heartbeat_ts = now

        remaining = self._remaining_unstarted_canonical_locked()
        if not remaining:
            self.phase = "complete"
            self.eval_end_ts = now
            self._finalize_locked()
            self.done_event.set()
            self.work_cv.notify_all()
            return

        if self._needs_pilot():
            seen_per_group: dict[str, int] = {}
            pilot_ids: list[str] = []
            rest_ids: list[str] = []
            for iid in remaining:
                g = self.items_by_id[iid]["group_id"]
                if seen_per_group.get(g, 0) < self.pilot_episodes_per_task:
                    seen_per_group[g] = seen_per_group.get(g, 0) + 1
                    pilot_ids.append(iid)
                else:
                    rest_ids.append(iid)
            if pilot_ids and rest_ids:
                self.phase = "pilot"
                self.pilot_start_ts = now
                self.pilot_queue = list(pilot_ids)
                self.pilot_item_ids = set(pilot_ids)
                self.provisional_queue = list(rest_ids)
                self._log(
                    {
                        "type": "phase_pilot_start",
                        "pilot_mode": self.pilot_mode,
                        "start_mode": self.start_mode,
                        "pilot_items": len(pilot_ids),
                        "remaining_items": len(rest_ids),
                        "resumed_items": self.resumed_items_count,
                    },
                    now,
                )
                self.work_cv.notify_all()
                return

        self._enter_main_phase_locked(now)

    def _ready_schedulable_nodes_locked(self) -> dict[str, NodeState]:
        return {
            nid: n
            for nid, n in self.nodes.items()
            if n.is_schedulable() and (n.ready or self.start_mode == "barrier")
        }

    def _enter_main_phase_locked(self, now: float) -> None:
        self.phase = "main"
        self.last_rebalance_ts = now
        if self.pilot_start_ts is not None and self.pilot_end_ts is None:
            self.pilot_end_ts = now

        remaining = self._remaining_unstarted_canonical_locked()
        self.provisional_queue.clear()
        sched_nodes = self._ready_schedulable_nodes_locked()
        alive_ids = sorted(sched_nodes.keys())

        if self.policy == "modulo":
            # Modulo uses all registered alive nodes so shard index semantics stay intact.
            all_alive = sorted(nid for nid, n in self.nodes.items() if n.is_schedulable())
            plan = plan_modulo(remaining, all_alive)
            for nid, iids in plan.items():
                self.nodes[nid].assigned_backlog = list(iids)
        elif self.policy == "speed_weighted":
            plan = plan_speed_weighted(remaining, sched_nodes)
            for nid, iids in plan.items():
                self.nodes[nid].assigned_backlog = list(iids)
        elif self.policy in ("cost_aware_static", "cost_aware_rebalance"):
            plan = plan_cost_aware_lpt(
                remaining,
                self.items_by_id,
                sched_nodes,
                self.estimator,
                now_ts=now,
                block_size=self.locality_block_size,
            )
            for nid, iids in plan.items():
                self.nodes[nid].assigned_backlog = list(iids)
        elif self.policy == "central_fifo":
            self.central_queue = list(remaining)
        elif self.policy == "central_lpt":
            self.central_queue = sorted(
                remaining,
                key=lambda iid: (
                    -self.estimator.task_priority_score(self.items_by_id[iid]["group_id"]),
                    self.items_by_id[iid]["group_id"],
                    self.items_by_id[iid]["ordinal"],
                ),
            )

        self._log(
            {
                "type": "phase_main_start",
                "policy": self.policy,
                "pilot_mode": self.pilot_mode,
                "start_mode": self.start_mode,
                "pilot_stream_assigned": self.pilot_stream_assigned,
                "remaining_items": len(remaining),
                "ready_nodes": alive_ids,
                "backlog_sizes": {nid: len(n.assigned_backlog) for nid, n in sorted(self.nodes.items())},
                "central_queue_size": len(self.central_queue),
                "estimates": self.estimator.snapshot(self.nodes),
            },
            now,
        )
        self.work_cv.notify_all()

    def _maybe_proactive_rebalance_locked(self, now: float, *, force: bool = False) -> None:
        """Proactively shift contiguous same-task blocks before nodes run dry."""
        if self.policy != "cost_aware_rebalance" or self.phase != "main":
            return
        if not force and (
            self.rebalance_interval_s <= 0.0
            or (now - self.last_rebalance_ts) < self.rebalance_interval_s
        ):
            return
        self.last_rebalance_ts = now
        ready_nodes = self._ready_schedulable_nodes_locked()
        if len(ready_nodes) < 2:
            return
        moves = rebalance_mid_run_blocks(
            ready_nodes,
            self.items_by_id,
            self.estimator,
            now,
        )
        if moves:
            self.mid_run_rebalance_events.extend(moves)
            for mv in moves:
                self._log(mv, now)
            self.work_cv.notify_all()

    def _redistribute_reclaimed_locked(self, reclaimed_ids: list[str], now: float, reason: str) -> None:
        clean = [iid for iid in reclaimed_ids if iid not in self.completed_results]
        if not clean:
            return
        if self.phase == "pilot":
            for iid in clean:
                if iid in self.pilot_item_ids:
                    self.pilot_queue.insert(0, iid)
                else:
                    self.provisional_queue.insert(0, iid)
            self.work_cv.notify_all()
            return

        if self.policy in ("central_fifo", "central_lpt"):
            self.central_queue = clean + self.central_queue
            if self.policy == "central_lpt":
                self.central_queue.sort(
                    key=lambda iid: (
                        -self.estimator.task_priority_score(self.items_by_id[iid]["group_id"]),
                        self.items_by_id[iid]["group_id"],
                        self.items_by_id[iid]["ordinal"],
                    )
                )
            self.work_cv.notify_all()
            return

        alive_nodes = self._ready_schedulable_nodes_locked()
        if not alive_nodes:
            self.provisional_queue.extend(clean)
            return

        for iid in clean:
            best_nid = min(
                sorted(alive_nodes),
                key=lambda nid: estimate_node_ert_s(
                    alive_nodes[nid], self.items_by_id, self.estimator, now, add_item_id=iid
                ),
            )
            alive_nodes[best_nid].assigned_backlog.append(iid)
            alive_nodes[best_nid].finished = False

        self._log(
            {
                "type": "reclaimed_redistributed",
                "reason": reason,
                "count": len(clean),
                "backlog_sizes": {nid: len(n.assigned_backlog) for nid, n in sorted(alive_nodes.items())},
            },
            now,
        )
        self.work_cv.notify_all()

    def check_lease_expiries(self) -> int:
        if self.lease_timeout_s <= 0.0:
            return 0
        reclaimed_total = 0
        with self.lock:
            if self.phase not in ("pilot", "main"):
                return 0
            now = time.monotonic()
            for nid, node in list(self.nodes.items()):
                if node.status == NodeStatus.DEAD or not node.ready:
                    continue
                if node.last_heartbeat_ts <= 0.0:
                    continue
                age = now - node.last_heartbeat_ts
                if age > self.lease_timeout_s:
                    node.status = NodeStatus.DEAD
                    reclaimed = list(node.leased_items.keys()) + list(node.assigned_backlog)
                    node.leased_items.clear()
                    node.assigned_backlog.clear()
                    node.requeued_on_failure += len(reclaimed)
                    reclaimed_total += len(reclaimed)
                    ev = {
                        "type": "node_dead_requeue",
                        "node_id": nid,
                        "silent_s": round(age, 2),
                        "requeued_items": len(reclaimed),
                    }
                    self.fault_events.append(ev)
                    self._log(ev, now)
                    self._redistribute_reclaimed_locked(reclaimed, now, reason=f"dead:{nid}")
            self._maybe_proactive_rebalance_locked(now)
        return reclaimed_total

    def register_node(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            now = time.monotonic()
            nid = str(payload["node_id"])
            joined_mid = self.phase in ("pilot", "main")
            node = NodeState(
                node_id=nid,
                gpu_device=str(payload["gpu_device"]),
                concurrency=int(payload["concurrency"]),
                replicas=int(payload.get("replicas", 1)),
                cpu_cores=payload.get("cpu_cores"),
                host=str(payload.get("host", "localhost")),
                last_heartbeat_ts=now,
                joined_mid_run=joined_mid,
            )
            self.estimator.init_node(node)
            self.nodes[nid] = node
            self._log(
                {
                    "type": "node_register",
                    "node_id": nid,
                    "gpu_device": node.gpu_device,
                    "concurrency": node.concurrency,
                    "replicas": node.replicas,
                    "cpu_cores": node.cpu_cores,
                    "joined_mid_run": joined_mid,
                },
                now,
            )
            return {
                "ok": True,
                "policy": self.policy,
                "pilot_mode": self.pilot_mode,
                "start_mode": self.start_mode,
                "static_bulk_fetch": self._is_static_policy() and self.lease_timeout_s <= 0.0,
                "total_items": len(self.canonical_item_ids),
                "completed_items": len(self.completed_results),
                "total_records": self.total_records,
                "phase": self.phase,
            }

    def mark_ready(self, node_id: str) -> dict[str, Any]:
        with self.lock:
            now = time.monotonic()
            node = self.nodes[node_id]
            node.last_heartbeat_ts = now
            newly_ready = not node.ready
            if newly_ready:
                node.ready = True
                if self.phase in ("pilot", "main"):
                    node.active_started_ts = now
                    node.joined_mid_run = True
                self._log({"type": "node_ready", "node_id": node_id}, now)

            if self.phase == "waiting_ready":
                should_start = (
                    (self.start_mode == "async" and any(n.ready for n in self.nodes.values()))
                    or (
                        len(self.nodes) >= self.expected_nodes
                        and all(n.ready for n in self.nodes.values())
                    )
                )
                if should_start:
                    self._start_evaluation_locked()
            elif self.phase == "main" and newly_ready:
                if self.provisional_queue:
                    reclaimed = list(self.provisional_queue)
                    self.provisional_queue.clear()
                    self._redistribute_reclaimed_locked(reclaimed, now, reason=f"join:{node_id}")
                # On async start or dynamic join, cleanly re-partition ALL unstarted backlogs
                # across all ready nodes in one shot (0.1ms) instead of piecemeal transfers!
                if self.policy == "cost_aware_rebalance":
                    ready_nodes = self._ready_schedulable_nodes_locked()
                    unstarted: list[str] = []
                    for rn in ready_nodes.values():
                        unstarted.extend(rn.assigned_backlog)
                        rn.assigned_backlog.clear()
                    if unstarted:
                        plan = plan_cost_aware_lpt(
                            unstarted,
                            self.items_by_id,
                            ready_nodes,
                            self.estimator,
                            now_ts=now,
                            block_size=self.locality_block_size,
                        )
                        for rnid, iids in plan.items():
                            ready_nodes[rnid].assigned_backlog = list(iids)
                        self._log(
                            {
                                "type": "join_repartition",
                                "joined_node": node_id,
                                "unstarted_items": len(unstarted),
                                "backlog_sizes": {
                                    rnid: len(ready_nodes[rnid].assigned_backlog)
                                    for rnid in sorted(ready_nodes)
                                },
                            },
                            now,
                        )
                self.work_cv.notify_all()

            return {
                "go": self.phase != "waiting_ready",
                "phase": self.phase,
                "ready_nodes": sum(1 for n in self.nodes.values() if n.ready),
                "expected_nodes": self.expected_nodes,
            }

    def heartbeat(self, node_id: str) -> dict[str, Any]:
        with self.lock:
            now = time.monotonic()
            node = self.nodes.get(node_id)
            if node is None:
                return {"ok": False, "error": f"unknown node {node_id}"}
            if node.status == NodeStatus.DEAD:
                return {"ok": False, "status": "dead", "phase": self.phase}
            node.last_heartbeat_ts = now
            return {"ok": True, "status": node.status.value, "phase": self.phase}

    def drain_node(self, node_id: str) -> dict[str, Any]:
        with self.lock:
            now = time.monotonic()
            node = self.nodes.get(node_id)
            if node is None:
                return {"ok": False, "error": f"unknown node {node_id}"}
            if node.status == NodeStatus.ALIVE:
                node.status = NodeStatus.DRAINING
                reclaimed = list(node.assigned_backlog)
                node.assigned_backlog.clear()
                self._log(
                    {
                        "type": "node_drain",
                        "node_id": node_id,
                        "reclaimed_backlog": len(reclaimed),
                        "inflight_remaining": len(node.leased_items),
                    },
                    now,
                )
                self._redistribute_reclaimed_locked(reclaimed, now, reason=f"drain:{node_id}")
                self.work_cv.notify_all()
            return {
                "ok": True,
                "node_id": node_id,
                "status": node.status.value,
                "inflight_remaining": len(node.leased_items),
            }

    def _pick_provisional_item_locked(self, node: NodeState) -> str | None:
        if not self.provisional_queue:
            return None
        if node.last_group_id is not None:
            for idx, iid in enumerate(self.provisional_queue[:24]):
                if self.items_by_id[iid]["group_id"] == node.last_group_id:
                    return self.provisional_queue.pop(idx)
        best_idx = 0
        best_score = -1.0
        for idx, iid in enumerate(self.provisional_queue[:32]):
            g = self.items_by_id[iid]["group_id"]
            if g in self.estimator.task_unit_samples:
                score = self.estimator.task_priority_score(g)
                if score > best_score:
                    best_score = score
                    best_idx = idx
        return self.provisional_queue.pop(best_idx)

    def _pull_once_locked(self, node_id: str, want: int, now: float) -> dict[str, Any]:
        node = self.nodes[node_id]
        node.last_heartbeat_ts = now

        if node.status == NodeStatus.DEAD:
            return {"action": "done", "items": []}
        if node.status == NodeStatus.DRAINING:
            if not node.leased_items:
                node.finished = True
            return {"action": "done", "items": [], "phase": self.phase}
        if self.phase == "waiting_ready":
            return {"action": "wait", "items": []}
        if self.phase == "complete":
            node.finished = True
            return {"action": "done", "items": [], "phase": self.phase}

        if self.phase == "pilot":
            assigned: list[dict[str, Any]] = []
            while len(assigned) < want:
                if self.pilot_queue:
                    iid = self.pilot_queue.pop(0)
                    node.leased_items[iid] = now
                    self.item_source[iid] = "pilot"
                    assigned.append(self.items_by_id[iid])
                    self._log(
                        {
                            "type": "assign",
                            "source": "pilot",
                            "node_id": node_id,
                            "item_id": iid,
                            "group_id": self.items_by_id[iid]["group_id"],
                        },
                        now,
                    )
                elif self.pilot_mode == "streaming" and self.provisional_queue:
                    iid = self._pick_provisional_item_locked(node)
                    if iid is None:
                        break
                    node.leased_items[iid] = now
                    self.item_source[iid] = "pilot_stream"
                    self.pilot_stream_assigned += 1
                    assigned.append(self.items_by_id[iid])
                    self._log(
                        {
                            "type": "assign",
                            "source": "pilot_stream",
                            "node_id": node_id,
                            "item_id": iid,
                            "group_id": self.items_by_id[iid]["group_id"],
                        },
                        now,
                    )
                else:
                    break
            if assigned:
                return {"action": "assign", "source": "pilot", "items": assigned}
            return {"action": "wait", "items": []}

        if self.phase == "main":
            if self._is_static_policy():
                assigned = []
                if self.lease_timeout_s <= 0.0:
                    batch_ids = list(node.assigned_backlog)
                    node.assigned_backlog.clear()
                else:
                    batch_ids = node.assigned_backlog[:want]
                    del node.assigned_backlog[: len(batch_ids)]
                for iid in batch_ids:
                    node.leased_items[iid] = now
                    self.item_source[iid] = f"static:{self.policy}"
                    assigned.append(self.items_by_id[iid])
                if assigned:
                    self._log(
                        {
                            "type": "assign",
                            "source": f"static:{self.policy}",
                            "node_id": node_id,
                            "count": len(assigned),
                        },
                        now,
                    )
                    return {"action": "assign", "source": "static", "items": assigned}
                if self.lease_timeout_s > 0.0 and len(self.completed_results) < len(
                    self.canonical_item_ids
                ):
                    return {"action": "wait", "items": []}
                node.finished = True
                return {"action": "done", "items": []}

            if self.policy in ("central_fifo", "central_lpt"):
                assigned = []
                while len(assigned) < want and self.central_queue:
                    pick_idx = 0
                    if self.policy == "central_lpt" and node.last_group_id is not None:
                        for idx, cand_id in enumerate(self.central_queue[:16]):
                            if self.items_by_id[cand_id]["group_id"] == node.last_group_id:
                                pick_idx = idx
                                break
                    iid = self.central_queue.pop(pick_idx)
                    node.leased_items[iid] = now
                    self.item_source[iid] = self.policy
                    assigned.append(self.items_by_id[iid])
                    self._log(
                        {
                            "type": "assign",
                            "source": self.policy,
                            "node_id": node_id,
                            "item_id": iid,
                            "group_id": self.items_by_id[iid]["group_id"],
                        },
                        now,
                    )
                if assigned:
                    return {"action": "assign", "source": self.policy, "items": assigned}
                if self.lease_timeout_s > 0.0 and len(self.completed_results) < len(
                    self.canonical_item_ids
                ):
                    return {"action": "wait", "items": []}
                node.finished = True
                return {"action": "done", "items": []}

            # cost_aware_rebalance: local backlog -> ERT-guarded tail steal -> optional speculative backup.
            assigned = []
            sources: list[str] = []
            while len(assigned) < want:
                if node.assigned_backlog:
                    pick_idx = 0
                    if node.last_group_id is not None:
                        for idx, cand_id in enumerate(node.assigned_backlog[:8]):
                            if self.items_by_id[cand_id]["group_id"] == node.last_group_id:
                                pick_idx = idx
                                break
                    iid = node.assigned_backlog.pop(pick_idx)
                    node.leased_items[iid] = now
                    self.item_source[iid] = "local"
                    assigned.append(self.items_by_id[iid])
                    sources.append("local")
                    self._log(
                        {
                            "type": "assign",
                            "source": "local",
                            "node_id": node_id,
                            "item_id": iid,
                            "group_id": self.items_by_id[iid]["group_id"],
                        },
                        now,
                    )
                else:
                    steal = select_tail_steal(
                        node_id,
                        self.nodes,
                        self.items_by_id,
                        self.estimator,
                        now,
                        min_gain_s=self.min_steal_gain_s,
                    )
                    if steal is not None:
                        victim_id, stolen_iid = steal
                        victim = self.nodes[victim_id]
                        victim.assigned_backlog.remove(stolen_iid)
                        victim.steals_given += 1
                        node.steals_taken += 1
                        node.leased_items[stolen_iid] = now
                        self.item_source[stolen_iid] = f"rebalance<-{victim_id}"
                        assigned.append(self.items_by_id[stolen_iid])
                        sources.append("rebalance")
                        ev = {
                            "type": "rebalance_steal",
                            "thief": node_id,
                            "victim": victim_id,
                            "item_id": stolen_iid,
                            "group_id": self.items_by_id[stolen_iid]["group_id"],
                            "thief_ert_after_s": round(
                                estimate_node_ert_s(node, self.items_by_id, self.estimator, now), 2
                            ),
                            "victim_ert_after_s": round(
                                estimate_node_ert_s(victim, self.items_by_id, self.estimator, now), 2
                            ),
                        }
                        self.steal_events.append(ev)
                        self._log(ev, now)
                        continue

                    if self.speculative_tail and not assigned:
                        spec = select_speculative_tail_backup(
                            node_id,
                            self.nodes,
                            self.items_by_id,
                            self.estimator,
                            now,
                            already_speculated=set(self.speculative_in_flight.keys()),
                        )
                        if spec is not None:
                            owner_id, spec_iid = spec
                            self.speculative_in_flight[spec_iid] = node_id
                            self.speculative_launches += 1
                            node.leased_items[spec_iid] = now
                            assigned.append(self.items_by_id[spec_iid])
                            sources.append("speculative_backup")
                            self._log(
                                {
                                    "type": "speculative_backup_launch",
                                    "helper": node_id,
                                    "primary": owner_id,
                                    "item_id": spec_iid,
                                    "group_id": self.items_by_id[spec_iid]["group_id"],
                                },
                                now,
                            )
                    break

            if assigned:
                return {"action": "assign", "source": sources[0], "items": assigned}
            any_unstarted = any(
                n.assigned_backlog
                for n in self.nodes.values()
                if n.status != NodeStatus.DEAD
            )
            still_incomplete = len(self.completed_results) < len(self.canonical_item_ids)
            if any_unstarted or (self.lease_timeout_s > 0.0 and still_incomplete):
                return {"action": "wait", "items": []}
            node.finished = True
            return {"action": "done", "items": [], "phase": self.phase}

        return {"action": "done", "items": []}

    def pull_work(self, node_id: str, want: int) -> dict[str, Any]:
        want = max(1, int(want))
        with self.work_cv:
            t0 = time.perf_counter()
            now = time.monotonic()
            resp = self._pull_once_locked(node_id, want, now)
            compute_ms = (time.perf_counter() - t0) * 1000.0

            # Condition-variable long-polling: avoid spinning HTTP requests while waiting,
            # yet wake immediately (<1ms) whenever work completes or state changes!
            if resp.get("action") == "wait" and self.long_poll_s > 0.0:
                self.work_cv.wait(timeout=self.long_poll_s)
                t1 = time.perf_counter()
                resp = self._pull_once_locked(node_id, want, time.monotonic())
                compute_ms += (time.perf_counter() - t1) * 1000.0

            self.rpc_count += 1
            self.rpc_durations_ms.append(compute_ms)
            return resp

    def report_complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.work_cv:
            t0 = time.perf_counter()
            now = time.monotonic()
            node_id = str(payload["node_id"])
            result_dict = payload["result"]
            outcome = WorkOutcome.from_raw(result_dict)

            node = self.nodes[node_id]
            node.last_heartbeat_ts = now
            node.leased_items.pop(outcome.item_id, None)

            if outcome.item_id in self.completed_results:
                self._log(
                    {
                        "type": "duplicate_completion_ignored",
                        "node_id": node_id,
                        "item_id": outcome.item_id,
                    },
                    now,
                )
            else:
                was_spec_win = self.speculative_in_flight.get(outcome.item_id) == node_id
                if was_spec_win:
                    self.speculative_wins += 1
                    self.item_source[outcome.item_id] = f"speculative_win:{node_id}"
                self.speculative_in_flight.pop(outcome.item_id, None)

                self.completed_results[outcome.item_id] = result_dict
                self.item_owner[outcome.item_id] = node_id
                prev_g = node.worker_last_group.get(outcome.worker_id)
                was_switch = prev_g is not None and prev_g != outcome.group_id
                if was_switch:
                    node.task_switches += 1
                node.worker_last_group[outcome.worker_id] = outcome.group_id

                source = self.item_source.get(outcome.item_id, "unknown")
                # Non-blocking enqueue to background group-commit WAL writer!
                self.wal.append(
                    item_id=outcome.item_id,
                    node_id=node_id,
                    source=source,
                    result=result_dict,
                    t_s=self._rel_t(now),
                )
                self.estimator.observe_completion(
                    node,
                    group_id=outcome.group_id,
                    work_units=float(outcome.total_steps),
                    worker_elapsed_s=max(0.05, outcome.total_elapsed_s),
                    now_ts=now,
                    item_expected_results=max(1, len(outcome.records)),
                    was_task_switch=was_switch,
                )
                self._log(
                    {
                        "type": "complete",
                        "node_id": node_id,
                        "worker_id": outcome.worker_id,
                        "item_id": outcome.item_id,
                        "group_id": outcome.group_id,
                        "steps": outcome.total_steps,
                        "elapsed_s": round(outcome.total_elapsed_s, 3),
                        "successes": outcome.successes,
                        "source": source,
                        "was_switch": was_switch,
                        "speculative_win": was_spec_win,
                        "completed_total": len(self.completed_results),
                    },
                    now,
                )

            if self.phase == "pilot" and self.pilot_item_ids.issubset(self.completed_results):
                self._enter_main_phase_locked(now)
            elif self.phase == "main":
                self._maybe_proactive_rebalance_locked(now)

            if (
                len(self.completed_results) == len(self.canonical_item_ids)
                and self.phase != "complete"
            ):
                self.phase = "complete"
                self.eval_end_ts = now
                self._finalize_locked()
                self.done_event.set()

            self.work_cv.notify_all()
            self.rpc_count += 1
            self.rpc_durations_ms.append((time.perf_counter() - t0) * 1000.0)
            return {
                "ok": True,
                "completed_items": len(self.completed_results),
                "total_items": len(self.canonical_item_ids),
                "phase": self.phase,
            }

    def status_snapshot(self) -> dict[str, Any]:
        with self.lock:
            now = time.monotonic()
            done_n = len(self.completed_results)
            total_n = len(self.canonical_item_ids)
            elapsed_s = self._rel_t(now)
            all_recs = [
                r
                for res in self.completed_results.values()
                for r in (res.get("records") or [])
            ]
            succ = sum(1 for r in all_recs if r.get("success"))
            nodes_view: dict[str, Any] = {}
            max_ert_s = 0.0
            for nid, n in sorted(self.nodes.items()):
                ert = (
                    estimate_node_ert_s(n, self.items_by_id, self.estimator, now)
                    if n.status != NodeStatus.DEAD and n.ready
                    else 0.0
                )
                max_ert_s = max(max_ert_s, ert)
                nodes_view[nid] = {
                    "gpu": n.gpu_device,
                    "K": n.concurrency,
                    "g": n.replicas,
                    "status": n.status.value,
                    "ready": n.ready,
                    "completed_items": n.completed_items,
                    "leased": len(n.leased_items),
                    "backlog": len(n.assigned_backlog),
                    "est_rate": round(n.est_pool_rate, 1),
                    "ert_s": round(ert, 1),
                    "steals_in": n.steals_taken,
                    "steals_out": n.steals_given,
                }
            return {
                "phase": self.phase,
                "policy": self.policy,
                "pilot_mode": self.pilot_mode,
                "start_mode": self.start_mode,
                "elapsed_s": round(elapsed_s, 1),
                "wall_total_s": round(now - self.created_ts, 1),
                "eta_s": round(max_ert_s, 1) if self.phase == "main" else None,
                "completed_items": done_n,
                "total_items": total_n,
                "resumed_items": self.resumed_items_count,
                "live_success_rate": round(succ / max(1, len(all_recs)), 4) if all_recs else 0.0,
                "rebalance_steals": len(self.steal_events),
                "mid_run_rebalances": len(self.mid_run_rebalance_events),
                "speculative_launches": self.speculative_launches,
                "fault_recoveries": len(self.fault_events),
                "nodes": nodes_view,
            }

    def _finalize_locked(self) -> None:
        # Guarantee async WAL queue is 100% fsynced to disk before finalizing summary.
        self.wal.flush()

        integrity = verify_canonical_integrity(
            canonical_item_ids=self.canonical_item_ids,
            completed_results=self.completed_results,
            expected_total_records=self.total_records,
        )
        if not integrity["coverage_verified"]:
            raise RuntimeError(f"Canonical integrity verification failed: {integrity}")

        ordered_results = [self.completed_results[iid] for iid in self.canonical_item_ids]
        official = self.backend.aggregate(ordered_results)

        all_records = [r for wr in ordered_results for r in (wr.get("records") or [])]
        total_successes = sum(1 for r in all_records if r.get("success"))
        total_steps = sum(int(r.get("steps", 0)) for r in all_records)
        end_ts = self.eval_end_ts or time.monotonic()
        makespan_s = max(1e-6, end_ts - (self.eval_start_ts or end_ts))
        wall_total_s = max(1e-6, end_ts - self.created_ts)
        pilot_s = (
            (self.pilot_end_ts - self.pilot_start_ts)
            if (self.pilot_start_ts is not None and self.pilot_end_ts is not None)
            else 0.0
        )

        per_node: dict[str, Any] = {}
        finish_times: list[float] = []
        for nid, n in sorted(self.nodes.items()):
            start_ts = n.active_started_ts or self.eval_start_ts or end_ts
            if n.last_complete_ts is not None:
                finish_s = max(0.0, n.last_complete_ts - (self.eval_start_ts or start_ts))
            else:
                finish_s = 0.0
            idle_s = max(0.0, makespan_s - finish_s) if n.status != NodeStatus.DEAD else 0.0
            if n.status != NodeStatus.DEAD:
                finish_times.append(finish_s)
            active_run_s = max(1e-6, (n.last_complete_ts or start_ts) - start_ts)
            per_node[nid] = {
                "gpu_device": n.gpu_device,
                "host": n.host,
                "status": n.status.value,
                "concurrency": n.concurrency,
                "replicas": n.replicas,
                "cpu_cores": n.cpu_cores,
                "completed_items": n.completed_items,
                "completed_episodes": n.completed_episodes,
                "completed_steps": n.completed_steps,
                "finish_s": round(finish_s, 3),
                "tail_idle_s": round(idle_s, 3),
                "effective_rate_steps_s": round(
                    n.completed_steps / active_run_s if n.completed_steps else 0.0, 2
                ),
                "steals_taken": n.steals_taken,
                "steals_given": n.steals_given,
                "requeued_on_failure": n.requeued_on_failure,
                "task_switches": n.task_switches,
                "joined_mid_run": n.joined_mid_run,
            }

        num_alive = max(1, len(finish_times))
        tail_idle_total_s = sum(max(0.0, makespan_s - t) for t in finish_times)
        tail_idle_ratio = tail_idle_total_s / (num_alive * makespan_s)
        mean_finish = sum(finish_times) / num_alive if finish_times else makespan_s
        imbalance_factor = makespan_s / max(1e-6, mean_finish)

        per_task: dict[str, Any] = {}
        task_recs: dict[str, list[dict[str, Any]]] = {}
        for wr in ordered_results:
            gid = str(wr["group_id"])
            task_recs.setdefault(gid, []).extend(wr.get("records") or [])
        for gid, recs in sorted(task_recs.items()):
            st = [int(r.get("steps", 0)) for r in recs]
            el = [float(r.get("elapsed_s", 0.0)) for r in recs]
            su = sum(1 for r in recs if r.get("success"))
            per_task[gid] = {
                "episodes": len(recs),
                "successes": su,
                "success_rate": round(su / max(1, len(recs)), 4),
                "mean_steps": round(statistics.mean(st), 1) if st else 0.0,
                "min_steps": min(st) if st else 0,
                "max_steps": max(st) if st else 0,
                "mean_elapsed_s": round(statistics.mean(el), 2) if el else 0.0,
                "max_elapsed_s": round(max(el), 2) if el else 0.0,
            }

        rpc_sorted = sorted(self.rpc_durations_ms)
        p95 = rpc_sorted[int(0.95 * (len(rpc_sorted) - 1))] if rpc_sorted else 0.0
        rpc_summary = {
            "count": self.rpc_count,
            "mean_ms": round(statistics.mean(rpc_sorted), 3) if rpc_sorted else 0.0,
            "p95_ms": round(p95, 3),
            "total_server_time_s": round(sum(rpc_sorted) / 1000.0, 4),
        }

        mid_rebal_items = sum(int(ev["count"]) for ev in self.mid_run_rebalance_events)

        summary = {
            "policy": self.policy,
            "pilot_mode": self.pilot_mode,
            "start_mode": self.start_mode,
            "used_cost_cache": self.used_cost_cache,
            "resumed_items": self.resumed_items_count,
            "pilot_stream_assigned": self.pilot_stream_assigned,
            "benchmark": self.backend.benchmark,
            "suite": self.backend.suite,
            "total_items": len(self.canonical_item_ids),
            "total_episodes": len(all_records),
            "total_steps": total_steps,
            "successes": total_successes,
            "success_rate": round(total_successes / max(1, len(all_records)), 6),
            "makespan_s": round(makespan_s, 3),
            "wall_total_s": round(wall_total_s, 3),
            "pilot_s": round(pilot_s, 3),
            "aggregate_steps_per_s": round(total_steps / makespan_s, 2),
            "tail_idle_total_s": round(tail_idle_total_s, 3),
            "tail_idle_ratio": round(tail_idle_ratio, 4),
            "load_imbalance_factor": round(imbalance_factor, 4),
            "rebalance_steals": len(self.steal_events),
            "mid_run_rebalance_moves": len(self.mid_run_rebalance_events),
            "mid_run_rebalance_items": mid_rebal_items,
            "speculative_launches": self.speculative_launches,
            "speculative_wins": self.speculative_wins,
            "fault_recoveries": len(self.fault_events),
            "task_switches_total": sum(n.task_switches for n in self.nodes.values()),
            "coordinator_rpc": rpc_summary,
            "integrity": integrity,
            "per_node": per_node,
            "per_task": per_task,
            "official_result": official,
            "estimates": self.estimator.snapshot(self.nodes),
            "steal_events": self.steal_events,
            "mid_run_rebalance_events": self.mid_run_rebalance_events,
            "fault_events": self.fault_events,
        }
        self.final_summary = summary

        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (self.output_dir / "records.json").write_text(
            json.dumps(
                [
                    {
                        "item_id": wr["item_id"],
                        "group_id": wr["group_id"],
                        "node_id": self.item_owner.get(wr["item_id"]),
                        "source": self.item_source.get(wr["item_id"]),
                        "record_id": r.get("record_id"),
                        "success": bool(r.get("success", False)),
                        "steps": int(r.get("steps", 0)),
                        "elapsed_s": round(float(r.get("elapsed_s", 0.0)), 3),
                    }
                    for wr in ordered_results
                    for r in (wr.get("records") or [])
                ],
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (self.output_dir / "cost_cache.json").write_text(
            json.dumps(
                self.estimator.export_cost_cache(
                    benchmark=self.backend.benchmark,
                    suite=self.backend.suite,
                ),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        self._log(
            {
                "type": "evaluation_complete",
                "makespan_s": summary["makespan_s"],
                "wall_total_s": summary["wall_total_s"],
                "success_rate": summary["success_rate"],
                "tail_idle_ratio": summary["tail_idle_ratio"],
                "rebalance_steals": summary["rebalance_steals"],
                "mid_run_rebalance_items": mid_rebal_items,
                "speculative_wins": self.speculative_wins,
                "fault_recoveries": summary["fault_recoveries"],
            },
            self.eval_end_ts,
        )


def make_http_handler(state: CoordinatorState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _check_auth(self) -> bool:
            if not state.auth_token:
                return True
            header = self.headers.get("Authorization", "")
            if header == f"Bearer {state.auth_token}":
                return True
            self._send_json(401, {"error": "unauthorized"})
            return False

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/status":
                self._send_json(200, state.status_snapshot())
            elif self.path == "/health":
                self._send_json(200, {"ok": True, "phase": state.phase})
            else:
                self._send_json(404, {"error": f"unknown path {self.path}"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            try:
                if self.path == "/register":
                    out = state.register_node(payload)
                elif self.path == "/ready":
                    out = state.mark_ready(str(payload["node_id"]))
                elif self.path == "/heartbeat":
                    out = state.heartbeat(str(payload["node_id"]))
                elif self.path == "/pull":
                    out = state.pull_work(str(payload["node_id"]), int(payload.get("want", 1)))
                elif self.path == "/complete":
                    out = state.report_complete(payload)
                elif self.path == "/drain":
                    out = state.drain_node(str(payload["node_id"]))
                else:
                    self._send_json(404, {"error": f"unknown path {self.path}"})
                    return
                self._send_json(200, out)
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"error": str(exc)})

    return Handler


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def run_coordinator_server(
    state: CoordinatorState,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    shutdown_grace_s: float = 3.0,
) -> dict[str, Any]:
    """Start HTTP server, lease/rebalance reaper thread, wait until completion."""
    server = _ReusableThreadingHTTPServer((host, port), make_http_handler(state))
    actual_port = int(server.server_address[1])
    ready_file = state.output_dir / "coordinator.ready"
    ready_file.write_text(
        json.dumps({"host": host, "port": actual_port, "policy": state.policy}) + "\n",
        encoding="utf-8",
    )

    stop_reaper = threading.Event()

    def _reaper_loop() -> None:
        interval = (
            max(0.5, min(2.0, state.lease_timeout_s / 4.0))
            if state.lease_timeout_s > 0
            else 2.0
        )
        while not stop_reaper.wait(interval):
            state.check_lease_expiries()

    reaper_thread = threading.Thread(target=_reaper_loop, daemon=True)
    reaper_thread.start()

    http_thread = threading.Thread(target=server.serve_forever, daemon=True)
    http_thread.start()
    print(
        f"[robosched-coordinator] listening on http://{host}:{actual_port} "
        f"policy={state.policy} pilot_mode={state.pilot_mode} start_mode={state.start_mode} "
        f"speculative={state.speculative_tail} items={len(state.canonical_item_ids)} "
        f"resumed={state.resumed_items_count} expected_nodes={state.expected_nodes}",
        flush=True,
    )
    try:
        state.done_event.wait()
        time.sleep(shutdown_grace_s)
    finally:
        stop_reaper.set()
        server.shutdown()
        server.server_close()
        state.wal.close()

    return state.final_summary or {}
