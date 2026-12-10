"""Core data models shared across Coordinator, NodeAgent, and Backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class NodeStatus(str, Enum):
    ALIVE = "alive"
    DRAINING = "draining"
    DEAD = "dead"


@dataclass(frozen=True)
class WorkItemSpec:
    """Backend-agnostic unit of evaluation work."""

    ordinal: int
    item_id: str
    group_id: str
    payload: dict[str, Any]
    expected_results: int = 1
    cost_hint: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "ordinal": int(self.ordinal),
            "item_id": str(self.item_id),
            "group_id": str(self.group_id),
            "payload": dict(self.payload),
            "expected_results": int(self.expected_results),
        }
        if self.cost_hint is not None:
            d["cost_hint"] = float(self.cost_hint)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkItemSpec":
        return cls(
            ordinal=int(data["ordinal"]),
            item_id=str(data["item_id"]),
            group_id=str(data["group_id"]),
            payload=dict(data.get("payload") or {}),
            expected_results=int(data.get("expected_results", 1)),
            cost_hint=(float(data["cost_hint"]) if data.get("cost_hint") is not None else None),
        )


@dataclass(frozen=True)
class WorkOutcome:
    """Standardized terminal result for a completed WorkItemSpec."""

    item_id: str
    group_id: str
    worker_id: int
    records: list[dict[str, Any]]
    raw_result: dict[str, Any]

    @property
    def total_steps(self) -> int:
        return sum(max(0, int(r.get("steps", 0))) for r in self.records)

    @property
    def total_elapsed_s(self) -> float:
        return sum(max(0.0, float(r.get("elapsed_s", 0.0))) for r in self.records)

    @property
    def successes(self) -> int:
        return sum(1 for r in self.records if bool(r.get("success", False)))

    @classmethod
    def from_raw(cls, result_dict: dict[str, Any]) -> "WorkOutcome":
        records = list(result_dict.get("records") or [])
        return cls(
            item_id=str(result_dict["item_id"]),
            group_id=str(result_dict["group_id"]),
            worker_id=int(result_dict.get("worker_id", 0)),
            records=records,
            raw_result=result_dict,
        )


@dataclass
class NodeState:
    """Coordinator-side live execution and telemetry state for one registered node."""

    node_id: str
    gpu_device: str
    concurrency: int
    replicas: int
    cpu_cores: int | None = None
    host: str = "localhost"
    status: NodeStatus = NodeStatus.ALIVE
    # Estimated aggregate throughput (work units / wall second; e.g. control steps / s).
    est_pool_rate: float = 40.0
    # Estimated single-worker throughput (work units / worker second).
    est_worker_rate: float = 20.0
    # Estimated warm single-worker rate (excluding cold task-switch setup latency).
    est_warm_worker_rate: float | None = None
    rate_samples: int = 0
    # Active wall time and liveness tracking.
    active_started_ts: float | None = None
    last_heartbeat_ts: float = 0.0
    last_complete_ts: float | None = None
    # Completion counters.
    completed_steps: int = 0
    completed_episodes: int = 0
    completed_items: int = 0
    completed_worker_elapsed_s: float = 0.0
    # Task locality state.
    last_group_id: str | None = None
    recent_groups: list[str] = field(default_factory=list)
    worker_last_group: dict[int, str] = field(default_factory=dict)
    # Two-tier buffering queues:
    # 1) assigned_backlog: assigned to this node, strictly unstarted, stealable.
    assigned_backlog: list[str] = field(default_factory=list)
    # 2) leased_items: currently leased to this node local queue (item_id -> lease_ts).
    leased_items: dict[str, float] = field(default_factory=dict)
    # Telemetry counters.
    steals_taken: int = 0
    steals_given: int = 0
    requeued_on_failure: int = 0
    task_switches: int = 0
    ready: bool = False
    finished: bool = False
    joined_mid_run: bool = False

    def is_schedulable(self) -> bool:
        return self.status == NodeStatus.ALIVE

    def effective_concurrency(self) -> int:
        return max(1, int(self.concurrency))
