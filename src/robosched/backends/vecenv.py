"""Auto-Refill GPU-Vectorized Environment Execution Engine (`--backend vecenv`).

Designed for massively parallel GPU simulators (ManiSkill3, Isaac Lab, Genesis,
MuJoCo MJX, and SpatialRT-accelerated environments) where one GPU steps E parallel
environments in lockstep with a batched VLA policy (`act_batch`).

Solves the **Vectorized In-Batch Tail-Padding Problem**:
- Traditional lockstep vectorized evaluation launches E episodes together and waits
  until ALL E environments terminate (`all(done)`) before starting the next batch.
  Under bimodal durations (e.g., 150 steps on success vs 520 steps on failure),
  if 1 out of 64 environments fails, the remaining 63 GPU env slots sit idle for
  370+ steps—wasting 60%+ of simulation and batched inference throughput!
- `AutoRefillVecEnvRunner` treats the E parallel env slots as a continuous pull-fed
  slot pool: the instant any subset `done_slots` terminates, their outcomes are
  committed to RoboSched Coordinator and fresh WorkItems are selectively reset into
  only those freed slots (`reset_slots(done_slots, new_items)`), keeping GPU batch
  occupancy close to 100% and streaming exact per-slot step progress to Coordinator.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from robosched.backends.base import EvalBackend
from robosched.backends.overlap import SplitStep, check_step
from robosched import profiling
from robosched.core.types import WorkItemSpec


@dataclass
class VecStepOutput:
    """Outputs for all E vectorized slots after advancing one control chunk."""

    observations: list[Any]
    dones: list[bool]
    successes: list[bool]
    steps_delta: list[int]
    progresses: list[float | None] | None = None
    infos: list[dict[str, Any]] | None = None


class VectorizedEnvAdapter(ABC):
    """Minimal 3-method protocol wrapping ManiSkill3 / Isaac Lab / SpatialRT / Gym VecEnv."""

    num_envs: int
    action_chunk_horizon: int = 1

    @abstractmethod
    def reset_slots(
        self,
        slot_indices: list[int],
        items: list[WorkItemSpec],
    ) -> list[Any]:
        """Selectively reset ONLY `slot_indices` for `items`; return their initial obs."""

    @abstractmethod
    def step_slots(
        self,
        active_slots: list[int],
        actions: list[Any],
    ) -> VecStepOutput:
        """Advance `active_slots` by one action (or action chunk) and return step outputs."""

    def close(self) -> None:
        return


class AutoRefillVecEnvRunner:
    """Continuous auto-refill slot executor eliminating vectorized in-batch padding bubbles."""

    def __init__(
        self,
        *,
        env: VectorizedEnvAdapter,
        act_batch_fn: Callable[[list[Any], list[WorkItemSpec]], list[Any]],
        pull_items_fn: Callable[[int], list[WorkItemSpec]],
        report_complete_fn: Callable[[dict[str, Any]], None],
        progress_fn: Callable[[dict[str, tuple[int, int | None]]], None] | None = None,
        effective_slots_fn: Callable[[], int] | None = None,
        is_cancelled_fn: Callable[[str], bool] | None = None,
        has_more_work_fn: Callable[[], bool] | None = None,
        report_many_fn: Callable[[list[dict[str, Any]]], None] | None = None,
        overlap_min_batch: int = 0,
    ) -> None:
        if type(overlap_min_batch) is not int or (overlap_min_batch != 0 and overlap_min_batch < 2):
            raise ValueError("overlap_min_batch must be 0 or an integer >=2")
        self.overlap_min_batch = overlap_min_batch
        self.env = env
        self.act_batch_fn = act_batch_fn
        self.pull_items_fn = pull_items_fn
        self.report_complete_fn = report_complete_fn
        self.report_many_fn = report_many_fn
        self.progress_fn = progress_fn
        self.effective_slots_fn = effective_slots_fn
        self.is_cancelled_fn = is_cancelled_fn
        self.has_more_work_fn = has_more_work_fn

        self.total_slot_steps_capacity = 0
        self.total_slot_steps_active = 0
        self.completed_episodes = 0
        self.cancelled_episodes = 0
        self.total_control_steps = 0

    def run_until_drained(self) -> dict[str, Any]:
        """Drive continuous auto-refill vectorized rollout until Coordinator drains all work."""
        act = profiling.bind("vector.policy", self.act_batch_fn)
        step = profiling.bind("vector.simulation", self.env.step_slots)
        split = SplitStep(act, step, VecStepOutput, self.overlap_min_batch) if self.overlap_min_batch else None
        try:
            return self._drive(act, step, split)
        finally:
            if split is not None:
                split.close()

    def _drive(self, act, step, split: SplitStep | None) -> dict[str, Any]:
        reset = profiling.bind("vector.reset", self.env.reset_slots)
        num_slots = int(self.env.num_envs)
        slot_item: list[WorkItemSpec | None] = [None] * num_slots
        slot_obs: list[Any] = [None] * num_slots
        slot_steps: list[int] = [0] * num_slots
        slot_t0: list[float] = [0.0] * num_slots

        no_more_work = False
        t_start = time.monotonic()

        while True:
            # 0. Evict any slots cooperatively cancelled by Coordinator (speculative loser).
            if self.is_cancelled_fn is not None:
                for slot_idx, item in enumerate(slot_item):
                    if item is not None and self.is_cancelled_fn(item.item_id):
                        slot_item[slot_idx] = None
                        slot_obs[slot_idx] = None
                        slot_steps[slot_idx] = 0
                        self.cancelled_episodes += 1
                        if split is not None:
                            split.invalidate()

            # 1. Refill all idle slots up to elastic target concurrency ceiling!
            cap = num_slots
            if self.effective_slots_fn is not None:
                cap = max(0, min(num_slots, int(self.effective_slots_fn())))
            active_now = sum(1 for it in slot_item if it is not None)
            free_slots = [i for i, it in enumerate(slot_item) if it is None]
            want = max(0, min(len(free_slots), cap - active_now))

            if want > 0 and not no_more_work:
                new_items = self.pull_items_fn(want)
                if new_items:
                    if len(new_items) > want:
                        raise ValueError("more assigned items than requested slots")
                    checkpoints = {it.checkpoint_id for it in slot_item if it is not None}
                    checkpoints.update(it.checkpoint_id for it in new_items)
                    if len(checkpoints) != 1:
                        raise ValueError("cross-checkpoint vector batch")
                    used = {it.item_id for it in slot_item if it is not None}
                    if len(used | {it.item_id for it in new_items}) != active_now + len(new_items):
                        raise ValueError("duplicate live vector item")
                    use_slots = free_slots[: len(new_items)]
                    if split is not None:
                        split.invalidate()
                    init_obs = reset(use_slots, new_items)
                    if len(init_obs) != len(new_items):
                        raise ValueError("reset count does not match assigned slots")
                    now_t = time.monotonic()
                    for idx, item, ob in zip(use_slots, new_items, init_obs):
                        slot_item[idx] = item
                        slot_obs[idx] = ob
                        slot_steps[idx] = 0
                        slot_t0[idx] = now_t
                elif self.has_more_work_fn is None or not self.has_more_work_fn():
                    no_more_work = True

            if self.has_more_work_fn is not None and not self.has_more_work_fn():
                no_more_work = True

            active_indices = [i for i, it in enumerate(slot_item) if it is not None]
            if not active_indices:
                if no_more_work:
                    break
                time.sleep(0.01)
                continue

            # 2. Run one batched VLA forward pass over ONLY active slots!
            active_obs = [slot_obs[i] for i in active_indices]
            active_items = [slot_item[i] for i in active_indices]
            if split is None:
                actions = act(active_obs, active_items)
                if len(actions) != len(active_indices):
                    raise ValueError("action count does not match active slots")
                out = check_step(step(active_indices, actions), len(active_indices))
            else:
                out = split.advance(active_indices, active_obs, active_items)
            completed: list[dict[str, Any]] = []
            self.total_slot_steps_capacity += num_slots
            self.total_slot_steps_active += len(active_indices)

            progress_map: dict[str, tuple[int, int | None]] = {}
            now_t = time.monotonic()
            for pos, slot_idx in enumerate(active_indices):
                item = slot_item[slot_idx]
                assert item is not None
                dt_steps = int(out.steps_delta[pos])
                if dt_steps < 1 or dt_steps != out.steps_delta[pos]:
                    raise ValueError("steps_delta must be a positive integer")
                slot_steps[slot_idx] += dt_steps
                self.total_control_steps += dt_steps
                slot_obs[slot_idx] = out.observations[pos]

                if out.dones[pos]:
                    elapsed_s = max(1e-4, now_t - slot_t0[slot_idx])
                    succ = bool(out.successes[pos])
                    prog = (
                        float(out.progresses[pos])
                        if (out.progresses is not None and out.progresses[pos] is not None)
                        else (1.0 if succ else 0.0)
                    )
                    rec: dict[str, Any] = {
                        "record_id": f"{item.item_id}-r0",
                        "group_id": item.group_id,
                        "success": succ,
                        "steps": slot_steps[slot_idx],
                        "elapsed_s": elapsed_s,
                        "progress": prog,
                        "metrics": dict((out.infos[pos] if out.infos else None) or {}),
                    }
                    if item.max_steps is not None:
                        rec["max_steps"] = int(item.max_steps)
                    completed.append(
                        {
                            "item_id": item.item_id,
                            "group_id": item.group_id,
                            "checkpoint_id": item.checkpoint_id,
                            "worker_id": slot_idx,
                            "records": [rec],
                        }
                    )
                    self.completed_episodes += 1
                    slot_item[slot_idx] = None
                    slot_obs[slot_idx] = None
                    slot_steps[slot_idx] = 0
                else:
                    progress_map[item.item_id] = (slot_steps[slot_idx], item.max_steps)

            if completed:
                if self.report_many_fn is not None:
                    self.report_many_fn(completed)
                else:
                    for result in completed:
                        self.report_complete_fn(result)
            if self.progress_fn is not None and progress_map:
                self.progress_fn(progress_map)

        elapsed_total = max(1e-6, time.monotonic() - t_start)
        profiling.count("slot_steps", self.total_slot_steps_active)
        profiling.count("slot_capacity", self.total_slot_steps_capacity)
        profiling.count("control_steps", self.total_control_steps)
        util = self.total_slot_steps_active / max(1, self.total_slot_steps_capacity)
        return {
            "completed_episodes": self.completed_episodes,
            "cancelled_episodes": self.cancelled_episodes,
            "total_control_steps": self.total_control_steps,
            "elapsed_s": round(elapsed_total, 4),
            "steps_per_s": round(self.total_control_steps / elapsed_total, 2),
            "slot_utilization": round(util, 4),
            "num_envs": num_slots,
        }


class VecEnvEvalBackend(EvalBackend):
    """First-class `--backend vecenv` EvalBackend pairing `VectorizedEnvAdapter` + batched policy.

    Supply a Python factory (`--python-backend mod:factory`) returning a `VecEnvEvalBackend`.
    Each NodeAgent runs `AutoRefillVecEnvRunner` natively connected to Coordinator `/pull`,
    `/complete`, live per-slot progress heartbeats, `--elastic-gpu`, and active cancellation.
    """

    name = "vecenv"

    def __init__(
        self,
        *,
        items: list[WorkItemSpec],
        env_factory: Callable[[str, int, Path], VectorizedEnvAdapter],
        policy_factory: Callable[[str, int], Callable[[list[Any], list[WorkItemSpec]], list[Any]]],
        switch_ckpt_fn: Callable[[str, str | None], float] | None = None,
        aggregate_fn: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
        benchmark: str = "vecenv",
        suite: str = "default",
        overlap_min_batch: int = 0,
    ) -> None:
        self.overlap_min_batch = overlap_min_batch
        self._items = list(items)
        self._env_factory = env_factory
        self._policy_factory = policy_factory
        self._switch_ckpt_fn = switch_ckpt_fn
        self._aggregate_fn = aggregate_fn
        self.benchmark = benchmark
        self.suite = suite
        self._env: VectorizedEnvAdapter | None = None
        self._act_batch_fn: Callable[[list[Any], list[WorkItemSpec]], list[Any]] | None = None

    def list_items(self) -> list[WorkItemSpec]:
        return list(self._items)

    def setup_node(
        self,
        *,
        gpu_device: str,
        concurrency: int,
        scratch_dir: Path,
    ) -> None:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        self._env = profiling.call("vector.env_setup", self._env_factory, gpu_device, concurrency, scratch_dir)
        try:
            self._act_batch_fn = profiling.call("vector.policy_setup", self._policy_factory, gpu_device, concurrency)
        except BaseException:
            self.teardown_node()
            raise

    def switch_checkpoint(self, checkpoint_id: str, checkpoint_path: str | None = None) -> float:
        if self._switch_ckpt_fn is not None:
            return float(self._switch_ckpt_fn(checkpoint_id, checkpoint_path))
        return 0.0

    def teardown_node(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None
        self._act_batch_fn = None

    def create_runner(
        self,
        *,
        pull_items_fn: Callable[[int], list[WorkItemSpec]],
        report_complete_fn: Callable[[dict[str, Any]], None],
        progress_fn: Callable[[dict[str, tuple[int, int | None]]], None] | None = None,
        effective_slots_fn: Callable[[], int] | None = None,
        is_cancelled_fn: Callable[[str], bool] | None = None,
        has_more_work_fn: Callable[[], bool] | None = None,
        report_many_fn: Callable[[list[dict[str, Any]]], None] | None = None,
    ) -> AutoRefillVecEnvRunner:
        if self._env is None or self._act_batch_fn is None:
            raise RuntimeError("VecEnvEvalBackend.setup_node() must be called before create_runner()")
        return AutoRefillVecEnvRunner(
            env=self._env,
            act_batch_fn=self._act_batch_fn,
            pull_items_fn=pull_items_fn,
            report_complete_fn=report_complete_fn,
            progress_fn=progress_fn,
            effective_slots_fn=effective_slots_fn,
            is_cancelled_fn=is_cancelled_fn,
            has_more_work_fn=has_more_work_fn,
            report_many_fn=report_many_fn,
            overlap_min_batch=self.overlap_min_batch,
        )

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
