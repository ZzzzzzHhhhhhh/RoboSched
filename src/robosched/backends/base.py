"""Backend abstraction allowing RoboScope Kit or any custom simulator to plug in."""

from __future__ import annotations

import importlib
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from robosched.core.types import WorkItemSpec


class EvalBackend(ABC):
    """Minimal backend protocol required by RoboSched Coordinator and NodeAgent.

    A custom simulator / RL / VLA evaluation script only needs to provide:
    1. `list_items()` -> canonical list of `WorkItemSpec`
    2. `aggregate(work_results)` -> official summary metrics dict
    3. Execution on each node (either via `execute_item()` in-process/thread-pool OR
       via an external worker pool managed by `RoboScopeBackend`).
    """

    name: str = "base"
    benchmark: str = "custom"
    suite: str = "default"

    @abstractmethod
    def list_items(self) -> list[WorkItemSpec]:
        """Return the deterministic canonical list of work items to evaluate."""

    @abstractmethod
    def aggregate(self, completed_results: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate raw completed item dicts into benchmark-official metrics."""

    def setup_node(
        self,
        *,
        gpu_device: str,
        concurrency: int,
        scratch_dir: Path,
    ) -> None:
        """Optional one-time per-node setup hook (e.g., load a persistent GPU model)."""

    def teardown_node(self) -> None:
        """Optional cleanup hook called when a NodeAgent exits."""

    def switch_checkpoint(self, checkpoint_id: str, checkpoint_path: str | None = None) -> float:
        """Optional hot checkpoint reload hook for barrier-free continuous multi-checkpoint sweeps."""
        return 0.0

    def set_progress_callback(self, cb: Callable[[str, int, int | None], None] | None) -> None:
        """Optional hook receiving live `(item_id, step, max_steps)` updates mid-episode."""
        return

    def cancel_item(self, item_id: str) -> bool:
        """Optional cooperative cancellation hook for redundant speculative copies."""
        return False

    def execute_item(
        self,
        item: WorkItemSpec,
        *,
        worker_id: int,
        gpu_device: str,
        scratch_dir: Path,
    ) -> dict[str, Any]:
        """Optional direct single-item execution for lightweight Python/custom backends."""
        raise NotImplementedError(
            f"Backend {self.name!r} uses a dedicated worker pool rather than execute_item()."
        )


class PythonFuncBackend(EvalBackend):
    """Lightweight generic backend wrapping any Python callable or module entry point.

    Users can plug in IsaacLab, ManiSkill, SimplerEnv, or custom evaluation scripts
    without adopting RoboScope Kit internals by passing `module.path:factory_fn` where
    `factory_fn(config_dict)` returns a `(items, runner_fn, aggregate_fn)` tuple or
    an `EvalBackend` subclass.
    """

    name = "python"

    def __init__(
        self,
        *,
        items: list[WorkItemSpec],
        runner_fn: Callable[[WorkItemSpec, int, str, Path], dict[str, Any]],
        aggregate_fn: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
        benchmark: str = "custom",
        suite: str = "default",
    ) -> None:
        self._items = list(items)
        self._runner_fn = runner_fn
        self._aggregate_fn = aggregate_fn
        self.benchmark = benchmark
        self.suite = suite

    def list_items(self) -> list[WorkItemSpec]:
        return list(self._items)

    def execute_item(
        self,
        item: WorkItemSpec,
        *,
        worker_id: int,
        gpu_device: str,
        scratch_dir: Path,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        res = self._runner_fn(item, worker_id, gpu_device, scratch_dir)
        elapsed = time.monotonic() - t0
        # Normalize convenience return formats into standard WorkResult dict.
        if "records" in res:
            res.setdefault("item_id", item.item_id)
            res.setdefault("group_id", item.group_id)
            res.setdefault("worker_id", worker_id)
            return res
        return {
            "item_id": item.item_id,
            "group_id": item.group_id,
            "worker_id": worker_id,
            "records": [
                {
                    "record_id": f"{item.item_id}-r0",
                    "group_id": item.group_id,
                    "success": bool(res.get("success", False)),
                    "steps": int(res.get("steps", 1)),
                    "elapsed_s": float(res.get("elapsed_s", elapsed)),
                    "metrics": dict(res.get("metrics") or {}),
                }
            ],
        }

    def aggregate(self, completed_results: list[dict[str, Any]]) -> dict[str, Any]:
        if self._aggregate_fn is not None:
            return self._aggregate_fn(completed_results)
        all_recs = [r for wr in completed_results for r in (wr.get("records") or [])]
        total = len(all_recs)
        succ = sum(1 for r in all_recs if r.get("success"))
        steps = sum(int(r.get("steps", 0)) for r in all_recs)
        return {
            "benchmark": self.benchmark,
            "suite": self.suite,
            "total_records": total,
            "successes": succ,
            "success_rate": round(succ / max(1, total), 6),
            "total_steps": steps,
        }


def load_python_backend(spec: str, config: dict[str, Any] | None = None) -> EvalBackend:
    """Load an `EvalBackend` from `module.path:attr` specification."""
    if ":" not in spec:
        raise ValueError(f"Expected 'module.path:factory_or_class', got {spec!r}")
    mod_name, attr_name = spec.split(":", 1)
    module = importlib.import_module(mod_name)
    obj = getattr(module, attr_name)
    inst = obj(config or {}) if callable(obj) else obj
    if isinstance(inst, EvalBackend):
        return inst
    raise TypeError(f"{spec!r} did not return an EvalBackend instance (got {type(inst)!r})")
