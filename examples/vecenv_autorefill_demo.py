#!/usr/bin/env python3
"""Auto-Refill GPU-Vectorized Environment Demo (ManiSkill3 / Isaac Lab / SpatialRT style).

Compares naive lockstep vectorized batching (all E envs wait until the slowest
failing env hits max_steps=520) vs RoboSched's `AutoRefillVecEnvRunner` (freed
slots immediately pull fresh episodes and selectively reset).

Run:
  PYTHONPATH=src python3 examples/vecenv_autorefill_demo.py
"""

from __future__ import annotations

import random
from typing import Any

from robosched.backends.vecenv import AutoRefillVecEnvRunner, VecStepOutput, VectorizedEnvAdapter
from robosched.core.types import WorkItemSpec


class SyntheticBimodalVecEnv(VectorizedEnvAdapter):
    """Minimal mock of a ManiSkill3 / Isaac Lab / SpatialRT GPU-vectorized environment."""

    def __init__(self, num_envs: int = 32, chunk_horizon: int = 8, horizon: int = 520) -> None:
        self.num_envs = num_envs
        self.action_chunk_horizon = chunk_horizon
        self.horizon = horizon
        self._target_steps: dict[int, int] = {}
        self._cur_steps: dict[int, int] = {}
        self._will_succeed: dict[int, bool] = {}

    def reset_slots(self, slot_indices: list[int], items: list[WorkItemSpec]) -> list[Any]:
        obs: list[Any] = []
        for idx, it in zip(slot_indices, items):
            rng = random.Random(it.effective_policy_seed())
            ok = rng.random() < 0.72
            self._will_succeed[idx] = ok
            self._target_steps[idx] = int(rng.uniform(110, 200)) if ok else self.horizon
            self._cur_steps[idx] = 0
            obs.append({"slot": idx, "task": it.group_id, "step": 0})
        return obs

    def step_slots(self, active_slots: list[int], actions: list[Any]) -> VecStepOutput:
        obs, dones, succs, deltas, progs = [], [], [], [], []
        for idx in active_slots:
            self._cur_steps[idx] += self.action_chunk_horizon
            done = self._cur_steps[idx] >= self._target_steps[idx]
            ok = bool(done and self._will_succeed[idx])
            obs.append({"slot": idx, "step": self._cur_steps[idx]})
            dones.append(done)
            succs.append(ok)
            deltas.append(self.action_chunk_horizon)
            progs.append(1.0 if ok else min(0.8, self._cur_steps[idx] / self.horizon))
        return VecStepOutput(
            observations=obs,
            dones=dones,
            successes=succs,
            steps_delta=deltas,
            progresses=progs,
        )


def main() -> None:
    num_envs = 32
    total_episodes = 256
    items = [
        WorkItemSpec(
            ordinal=i,
            item_id=f"task-{i % 8:02d}-ep-{i // 8:03d}",
            group_id=f"task-{i % 8:02d}",
            payload={"idx": i},
            max_steps=520,
        )
        for i in range(total_episodes)
    ]

    # 1) Measure naive lockstep vectorized batching (chunks of E=32, wait until max(steps) per wave).
    lockstep_slot_steps_active = 0
    lockstep_slot_steps_capacity = 0
    for start in range(0, total_episodes, num_envs):
        wave = items[start : start + num_envs]
        wave_steps = []
        for it in wave:
            rng = random.Random(it.effective_policy_seed())
            ok = rng.random() < 0.72
            wave_steps.append(int(rng.uniform(110, 200)) if ok else 520)
        wave_max = max(wave_steps)
        lockstep_slot_steps_active += sum(wave_steps)
        lockstep_slot_steps_capacity += len(wave) * wave_max
    lockstep_util = lockstep_slot_steps_active / lockstep_slot_steps_capacity

    # 2) Run RoboSched AutoRefillVecEnvRunner over the exact same 256 seeded episodes!
    queue = list(items)
    completed: list[dict[str, Any]] = []

    def pull_fn(want: int) -> list[WorkItemSpec]:
        take = queue[:want]
        del queue[: len(take)]
        return take

    env = SyntheticBimodalVecEnv(num_envs=num_envs, chunk_horizon=8, horizon=520)
    runner = AutoRefillVecEnvRunner(
        env=env,
        act_batch_fn=lambda obs_list, item_list: [[0.0] * 7 for _ in obs_list],
        pull_items_fn=pull_fn,
        report_complete_fn=completed.append,
    )
    stats = runner.run_until_drained()
    gain = stats["slot_utilization"] / max(1e-6, lockstep_util)
    print(f"Vectorized Eval ({total_episodes} bimodal episodes, E={num_envs} parallel GPU slots):")
    print(f"  Naive Lockstep Batching slot utilization: {lockstep_util*100:5.1f}%")
    print(f"  RoboSched Auto-Refill slot utilization:   {stats['slot_utilization']*100:5.1f}% ({gain:.2f}x higher effective GPU occupancy!)")
    print(f"  Completed={len(completed)}/{total_episodes}  total_steps={stats['total_control_steps']}")


if __name__ == "__main__":
    main()
