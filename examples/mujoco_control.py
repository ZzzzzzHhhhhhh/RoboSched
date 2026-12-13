"""Optional CPU rollout backend for stock Gymnasium Walker2d, HalfCheetah and Hopper v4.

The coordinator imports only the manifest. Workers use Gymnasium resets and either
its step() implementation or native MuJoCo Batch with active-slot indexing. See
docs/mujoco_control.md for the exact reward/termination and timing boundaries.
"""

from __future__ import annotations

import hashlib
import statistics

from robosched.backends.vecenv import (
    VecEnvEvalBackend,
    VecStepOutput,
    VectorizedEnvAdapter,
)
from robosched.core.types import WorkItemSpec

TASKS = ("Walker2d", "Hopper", "HalfCheetah")


class ControlSlots(VectorizedEnvAdapter):
    def __init__(self, task, slots, engine="batch", threads=4, audit=False):
        import gymnasium as gym
        import mujoco
        import numpy as np

        if (
            task not in TASKS
            or engine not in ("gym", "batch")
            or min(slots, threads) < 1
        ):
            raise ValueError("invalid task, engine or worker count")
        self.task = task
        self.num_envs = slots
        self.np = np
        self.mj = mujoco
        self.audit = audit
        self.envs = [
            gym.make(task + "-v4") for _ in range(slots if engine == "gym" else 1)
        ]
        self.base = u = self.envs[0].unwrapped
        self.limit = self.envs[0].spec.max_episode_steps
        if self.limit != 1000 or not u._exclude_current_positions_from_observation:
            raise ValueError("requires unmodified v4 observations and 1000-step limit")
        self.batch = None
        if engine == "batch":
            from mujoco.batch import Batch

            self.batch = Batch(u.model, nsim=slots, nthread=min(slots, threads))
            self.q = self.batch.bind("qpos")
            self.v = self.batch.bind("qvel")
            self.ctrl = self.batch.bind("ctrl")
            self.dt = u.dt
            self.skip = u.frame_skip
        self.age = np.zeros(slots, dtype=np.int64)
        self.rewards = np.empty((slots, self.limit), np.float64)
        self.all_ids = list(range(slots))
        if audit:
            self.obs = np.empty(
                (slots, self.limit + 1, *u.observation_space.shape), np.float64
            )
            self.acts = np.empty((slots, self.limit, *u.action_space.shape), np.float32)
        self.ids = np.arange(slots, dtype=np.int32)

    def reset_slots(self, slot_indices, items):
        out = []
        for i, item in zip(slot_indices, items, strict=True):
            if item.group_id != self.task:
                raise ValueError("manifest task differs from worker")
            e = self.envs[0 if self.batch is not None else i]
            obs, _ = e.reset(seed=item.effective_env_seed())
            self.age[i] = 0
            if self.batch is not None:
                self.mj.mj_getState(
                    self.base.model,
                    self.base.data,
                    self.batch.state[i],
                    self.mj.mjtState.mjSTATE_INTEGRATION,
                )
            if self.audit:
                self.obs[i, 0] = obs
            out.append(obs)
        return out

    def _native(self, idx, ids, actions):
        """Default Gymnasium v4 scoring only. No sensors, contacts or render outputs are consumed."""
        np = self.np
        u = self.base
        x0 = self.q[idx, 0].copy()
        self.ctrl[idx] = actions
        # MuJoCo requires sorted simulation ids. Gather observations in caller order.
        self.batch.step(ids=None if ids is None else np.sort(ids), nstep=self.skip)
        q, v = self.q[idx], self.v[idx]
        reward = u._forward_reward_weight * ((q[:, 0] - x0) / self.dt)
        if self.task == "HalfCheetah":
            term = np.zeros(len(actions), dtype=bool)
            vel = v
        else:
            zlo, zhi = u._healthy_z_range
            alo, ahi = u._healthy_angle_range
            healthy = (
                (zlo < q[:, 1]) & (q[:, 1] < zhi) & (alo < q[:, 2]) & (q[:, 2] < ahi)
            )
            if self.task == "Hopper":
                lo, hi = u._healthy_state_range
                healthy &= ((lo < q[:, 2:]) & (q[:, 2:] < hi)).all(1)
                healthy &= ((lo < v) & (v < hi)).all(1)
            term = (~healthy) & u._terminate_when_unhealthy
            reward += (healthy | u._terminate_when_unhealthy) * u._healthy_reward
            vel = np.clip(v, -10.0, 10.0)
        reward -= u._ctrl_cost_weight * np.square(actions).sum(axis=1)
        return (
            np.concatenate((q[:, 1:], vel), axis=1),
            reward,
            term,
            self.age[idx] + 1 >= self.limit,
        )

    def step_slots(self, active_slots, actions):
        np = self.np
        n = len(active_slots)
        a = np.asarray(actions)
        if (
            a.dtype != np.float32
            or a.shape != (n, self.base.model.nu)
            or not np.isfinite(a).all()
        ):
            raise ValueError("expected finite float32 action per slot")
        full = active_slots == self.all_ids
        if not full and (
            not n
            or min(active_slots) < 0
            or max(active_slots) >= self.num_envs
            or len(set(active_slots)) != n
        ):
            raise ValueError("expected distinct valid active slots")
        ids = self.ids if full else np.asarray(active_slots, dtype=np.int32)
        idx = slice(None) if full else ids
        if self.batch is None:
            rows = [self.envs[i].step(x) for i, x in zip(active_slots, a, strict=True)]
            ob, rew, term, trunc, _ = zip(*rows)
            ob, rew, term, trunc = map(np.asarray, (ob, rew, term, trunc))
        else:
            ob, rew, term, trunc = self._native(idx, None if full else ids, a)
        t = self.age[idx]
        self.rewards[ids, t] = rew
        if self.audit:
            self.acts[ids, t] = a
            self.obs[ids, t + 1] = ob
        self.age[idx] += 1
        done = term | trunc
        infos = [None] * n
        for j in np.flatnonzero(done):
            i = active_slots[j]
            h = int(self.age[i])
            r = self.rewards[i, :h]
            record = {
                "return": float(r.sum()),
                "terminated": bool(term[j]),
                "truncated": bool(trunc[j]),
            }
            if self.audit:
                for key, values in (
                    ("actions", self.acts[i, :h]),
                    ("obs", self.obs[i, : h + 1]),
                    ("rewards", r),
                ):
                    record[key] = hashlib.sha256(values.tobytes()).hexdigest()
            infos[j] = record
        # Success is only an envelope field here. Use return and the two terminal flags.
        return VecStepOutput(ob, done, trunc & ~term, [1] * n, infos=infos)

    def close(self):
        for e in self.envs:
            e.close()
        self.envs = []
        self.batch = None


def make_items(task, count, start):
    if task not in TASKS or count < 1 or start < 0:
        raise ValueError("invalid control manifest")
    return [
        WorkItemSpec(
            i, f"{task}-{seed}", task, {"seed": seed}, env_seed=seed, max_steps=1000
        )
        for i, seed in enumerate(range(start, start + count))
    ]


def policy(task, mode, cache=None):
    import numpy as np
    import torch
    from mujoco_sac import actor, predict

    if mode not in ("native", "grouped", "single"):
        raise ValueError("unknown actor mode")
    weights = actor(task, cache)
    torch.set_num_threads(1)

    @torch.inference_mode()
    def act(obs, items):
        x = torch.from_numpy(np.asarray(obs, dtype=np.float32))
        if mode == "single":
            return torch.cat([predict(row[None], weights, mode) for row in x]).numpy()
        return predict(x, weights, mode).numpy()

    return act


def make_backend(config):
    """One fixed checkpoint per run. The control policy uses deterministic mean actions."""
    task = config.get("task", "Walker2d")
    engine = config.get("engine", "batch")
    mode = config.get("actor", "grouped")
    threads = int(config.get("threads", 4))
    audit = config.get("audit", False)
    overlap = config.get("overlap_min_batch", 0)
    if type(overlap) is not int or (overlap != 0 and overlap < 2):
        raise ValueError("overlap_min_batch must be zero or an integer >=2")
    if overlap and (engine != "batch" or mode != "grouped"):
        raise ValueError("overlap requires the native engine and grouped stateless SAC actor")
    if type(audit) is not bool:
        raise ValueError("audit must be a boolean")
    items = make_items(
        task, int(config.get("episodes", 64)), int(config.get("start", 0))
    )

    def aggregate(completed):
        metrics = [r["records"][0]["metrics"] for r in completed]
        return {
            "task": task,
            "engine": engine,
            "actor": mode,
            "threads": threads,
            "audit": audit,
            "overlap_min_batch": overlap,
            "episodes": len(metrics),
            "mean_return": statistics.mean(m["return"] for m in metrics)
            if metrics
            else None,
            "terminated": sum(m["terminated"] for m in metrics),
        }

    def fixed(*args):
        raise ValueError("this example supports one fixed SAC actor per run")

    return VecEnvEvalBackend(
        items=items,
        benchmark="mujoco_control",
        suite=task + "-v4",
        env_factory=lambda gpu, k, scratch: ControlSlots(
            task, k, engine, threads, audit
        ),
        policy_factory=lambda gpu, k: policy(task, mode, config.get("cache")),
        switch_ckpt_fn=fixed,
        aggregate_fn=aggregate,
        overlap_min_batch=overlap,
    )
