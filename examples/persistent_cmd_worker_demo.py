#!/usr/bin/env python3
"""Persistent worker demo (`--backend persistent-cmd`) using the 5-line `robosched.worker` SDK.

Showcases:
- Zero model reload across episodes
- Live intra-episode step progress streaming (`ctx.report_progress`)
- Cooperative speculative cancellation (`ctx.is_cancelled`)
- Barrier-free mid-run checkpoint hot-swap (`load_ckpt_fn`)

Run locally with zero GPUs:
  robosched run --backend persistent-cmd \
    --tasks pick_cube,open_drawer,stack_blocks,pour_water --episodes 6 \
    --cmd "python3 examples/persistent_cmd_worker_demo.py" \
    --node fast_gpu:0:4:1 --node slow_gpu:1:1:1 \
    --start-mode async --speculative-mode seed_coupled \
    --output-dir runs/persistent_demo
"""

from __future__ import annotations

import hashlib
import os
import random
import time

from robosched.worker import EpisodeContext, run_worker_loop

ACTIVE_CKPT = ["default"]


def load_ckpt(checkpoint_id: str, checkpoint_path: str | None) -> None:
    ACTIVE_CKPT[0] = checkpoint_id
    time.sleep(0.02)  # Simulate warm weight hot-swap without restarting simulator.


def eval_episode(ctx: EpisodeContext) -> dict:
    gpu_id = ctx.gpu_device
    slow_factor = 1.0 + 0.6 * (int(gpu_id) % 2) if gpu_id.isdigit() else 1.0
    step_s = float(os.environ.get("ROBOSCHED_DEMO_STEP_MS", "0.25")) / 1000.0
    max_steps = int(ctx.max_steps or 520)

    # Deterministic per-episode RNG driven by canonical `policy_seed` -> 0.0% speculative bias.
    rng = random.Random(ctx.policy_seed)
    ck = ACTIVE_CKPT[0] if ACTIVE_CKPT[0] != "default" else ctx.checkpoint_id
    ck_bonus = 0.20 if "best" in ck else (-0.15 if "early" in ck else 0.0)
    task_h = int.from_bytes(hashlib.blake2s(ctx.group_id.encode("utf-8"), digest_size=2).digest(), "big")
    base_sr = max(0.05, min(0.95, 0.55 + (task_h % 3) * 0.15 + ck_bonus))
    success = rng.random() < base_sr
    target_steps = int(rng.uniform(110, 220)) if success else max_steps

    chunks = 4
    steps_done = 0
    digest = ctx.trajectory_digest()
    for c in range(1, chunks + 1):
        if ctx.is_cancelled():
            return {
                "success": False,
                "steps": max(1, steps_done),
                "max_steps": max_steps,
                "cancelled": True,
            }
        cur_step = min(target_steps, int(target_steps * c / chunks))
        digest.record_input(ctx.group_id, ck, cur_step)
        digest.record_action(c, cur_step, ck)
        time.sleep((target_steps / chunks) * step_s * slow_factor)
        steps_done = cur_step
        digest.record_state(cur_step, success if cur_step == target_steps else False)
        if cur_step < target_steps:
            ctx.report_progress(cur_step, max_steps=max_steps)

    return {
        "success": success,
        "steps": target_steps,
        "max_steps": max_steps,
        "progress": 1.0 if success else round(rng.uniform(0.2, 0.65), 3),
        "metrics": {"gpu": gpu_id, "checkpoint": ck},
        "metadata": digest.to_metadata(),
    }


if __name__ == "__main__":
    run_worker_loop(eval_episode, load_ckpt_fn=load_ckpt)
