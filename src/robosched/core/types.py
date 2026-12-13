"""Core data models shared across Coordinator, NodeAgent, Backends, and Serving."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class NodeStatus(str, Enum):
    ALIVE = "alive"
    DRAINING = "draining"
    DEAD = "dead"


def derive_canonical_seed(item_id: str, checkpoint_id: str = "default") -> int:
    """Derive a reproducible 31-bit canonical RNG seed for an evaluation item.

    Identical seeds alone do not guarantee identical trajectories across devices.
    """
    digest = hashlib.sha256(f"{checkpoint_id}:{item_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


@dataclass(frozen=True)
class WorkItemSpec:
    """Backend-agnostic canonical unit of closed-loop embodied evaluation work."""

    ordinal: int
    item_id: str
    group_id: str
    payload: dict[str, Any]
    expected_results: int = 1
    cost_hint: float | None = None
    # Multi-checkpoint & multi-suite continuous orchestration metadata.
    checkpoint_id: str = "default"
    suite_id: str = "default"
    # Censored-bimodal survival and replication metadata.
    max_steps: int | None = None
    policy_seed: int | None = None
    deterministic: bool = False
    env_seed: int | None = None

    def __post_init__(self) -> None:
        if type(self.deterministic) is not bool:
            raise ValueError("deterministic must be a JSON boolean")
        for name, value in (("policy_seed", self.policy_seed), ("env_seed", self.env_seed)):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.expected_results < 1 or (self.max_steps is not None and self.max_steps < 1):
            raise ValueError("expected_results and max_steps must be positive")

    def effective_env_seed(self) -> int:
        if self.env_seed is not None:
            return self.env_seed
        for key in ("env_seed", "seed"):
            value = self.payload.get(key)
            if type(value) is int and value >= 0:
                return value
        base_id = self.item_id.removeprefix(f"{self.checkpoint_id}::")
        return derive_canonical_seed(base_id, "environment")

    def effective_policy_seed(self) -> int:
        if self.policy_seed is not None:
            return int(self.policy_seed)
        return derive_canonical_seed(self.item_id, self.checkpoint_id)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "ordinal": int(self.ordinal),
            "item_id": str(self.item_id),
            "group_id": str(self.group_id),
            "payload": dict(self.payload),
            "expected_results": int(self.expected_results),
            "checkpoint_id": str(self.checkpoint_id),
            "suite_id": str(self.suite_id),
            "policy_seed": self.effective_policy_seed(),
            "env_seed": self.effective_env_seed(),
            "deterministic": bool(self.deterministic),
        }
        if self.cost_hint is not None:
            d["cost_hint"] = float(self.cost_hint)
        if self.max_steps is not None:
            d["max_steps"] = int(self.max_steps)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkItemSpec":
        item_id = str(data["item_id"])
        checkpoint_id = str(data.get("checkpoint_id", "default"))
        raw_seed = data.get("policy_seed")
        return cls(
            ordinal=int(data["ordinal"]),
            item_id=item_id,
            group_id=str(data["group_id"]),
            payload=dict(data.get("payload") or {}),
            expected_results=int(data.get("expected_results", 1)),
            cost_hint=(float(data["cost_hint"]) if data.get("cost_hint") is not None else None),
            checkpoint_id=checkpoint_id,
            suite_id=str(data.get("suite_id", "default")),
            max_steps=(int(data["max_steps"]) if data.get("max_steps") is not None else None),
            policy_seed=raw_seed,
            env_seed=data.get("env_seed"),
            deterministic=data.get("deterministic", False),
        )


@dataclass(frozen=True)
class WorkOutcome:
    """Standardized terminal result for a completed WorkItemSpec."""

    item_id: str
    group_id: str
    worker_id: int
    records: list[dict[str, Any]]
    raw_result: dict[str, Any]
    checkpoint_id: str = "default"
    suite_id: str = "default"

    @property
    def total_steps(self) -> int:
        return sum(max(0, int(r.get("steps", 0))) for r in self.records)

    @property
    def total_elapsed_s(self) -> float:
        return sum(max(0.0, float(r.get("elapsed_s", 0.0))) for r in self.records)

    @property
    def successes(self) -> int:
        return sum(1 for r in self.records if bool(r.get("success", False)))

    @property
    def success_rate(self) -> float:
        if not self.records:
            return 0.0
        return self.successes / len(self.records)

    @property
    def mean_progress(self) -> float:
        """Continuous bounded task progress in [0, 1]; falls back to binary success."""
        if not self.records:
            return 0.0
        vals: list[float] = []
        for r in self.records:
            p = r.get("progress")
            if p is None and isinstance(r.get("metrics"), dict):
                p = r["metrics"].get("progress")
            if p is not None:
                vals.append(min(1.0, max(0.0, float(p))))
            else:
                vals.append(1.0 if bool(r.get("success", False)) else 0.0)
        return sum(vals) / len(vals)

    @property
    def max_steps(self) -> int | None:
        hs = [int(r["max_steps"]) for r in self.records if r.get("max_steps") is not None]
        if hs:
            return max(hs)
        raw_h = self.raw_result.get("max_steps")
        return int(raw_h) if raw_h is not None else None

    @classmethod
    def from_raw(cls, result_dict: dict[str, Any]) -> "WorkOutcome":
        records = list(result_dict.get("records") or [])
        return cls(
            item_id=str(result_dict["item_id"]),
            group_id=str(result_dict["group_id"]),
            worker_id=int(result_dict.get("worker_id", 0)),
            records=records,
            raw_result=result_dict,
            checkpoint_id=str(result_dict.get("checkpoint_id", "default")),
            suite_id=str(result_dict.get("suite_id", "default")),
        )


@dataclass
class NodeState:
    """Coordinator-side live execution, progress, and telemetry state for one registered node."""

    node_id: str
    gpu_device: str
    concurrency: int
    replicas: int
    cpu_cores: int | None = None
    host: str = "localhost"
    status: NodeStatus = NodeStatus.ALIVE
    # Elastic concurrency ceiling modulated by live shared-GPU telemetry (<= concurrency).
    target_concurrency: int = 0
    # Estimated aggregate throughput (work units / wall second; e.g. control steps / s).
    est_pool_rate: float = 40.0
    # Estimated single-worker throughput (work units / worker second).
    est_worker_rate: float = 20.0
    # Estimated warm single-worker rate (excluding cold task-switch setup latency).
    est_warm_worker_rate: float | None = None
    # Nonlinear batch-throughput curve parameters: R(k) = a * k / (1 + b * (k - 1)).
    batch_curve_a: float | None = None
    batch_curve_b: float = 0.08
    batch_rate_samples: dict[int, list[float]] = field(default_factory=dict)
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
    # Task & checkpoint locality state.
    last_group_id: str | None = None
    recent_groups: list[str] = field(default_factory=list)
    worker_last_group: dict[int, str] = field(default_factory=dict)
    active_checkpoint: str = "default"
    checkpoint_switches: int = 0
    # Two-tier buffering queues:
    # 1) assigned_backlog: assigned to this node, strictly unstarted, stealable.
    assigned_backlog: list[str] = field(default_factory=list)
    # 2) leased_items: currently leased to this node local queue (item_id -> lease_ts).
    leased_items: dict[str, float] = field(default_factory=dict)
    # Live intra-episode step progress piggybacked on heartbeats: item_id -> (step, max_steps).
    inflight_progress: dict[str, tuple[int, int | None]] = field(default_factory=dict)
    # Live GPU headroom telemetry (shared-cluster interference tracking).
    gpu_free_gib: float | None = None
    gpu_total_gib: float | None = None
    gpu_util_pct: int | None = None
    # Telemetry counters.
    steals_taken: int = 0
    steals_given: int = 0
    requeued_on_failure: int = 0
    task_switches: int = 0
    ready: bool = False
    finished: bool = False
    joined_mid_run: bool = False

    def __post_init__(self) -> None:
        if self.target_concurrency <= 0:
            self.target_concurrency = max(1, int(self.concurrency))

    def is_schedulable(self) -> bool:
        return self.status == NodeStatus.ALIVE

    def effective_concurrency(self) -> int:
        base = max(1, int(self.concurrency))
        tgt = int(self.target_concurrency) if self.target_concurrency > 0 else base
        return max(1, min(base, tgt))
