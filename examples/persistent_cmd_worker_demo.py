#!/usr/bin/env python3
"""Persistent worker demo (`--backend persistent-cmd`) with zero model reload,
live intra-episode step progress streaming, and barrier-free checkpoint hot-swap.

Run locally with zero GPUs:
  robosched run --backend persistent-cmd \
    --tasks pick_cube,open_drawer,stack_blocks,pour_water --episodes 6 \
    --cmd "python3 examples/persistent_cmd_worker_demo.py" \
    --node fast_gpu:0:4:1 --node slow_gpu:1:1:1 \
    --start-mode async --speculative-mode seed_coupled \
    --output-dir runs/persistent_demo
"""

from __future__ import annotations

import json
import os
import random
import sys
import time


def main() -> None:
    gpu_id = os.environ.get("ROBOSCHED_GPU", "0")
    slow_factor = 1.0 + 0.6 * (int(gpu_id) % 2) if gpu_id.isdigit() else 1.0
    step_s = float(os.environ.get("ROBOSCHED_DEMO_STEP_MS", "0.25")) / 1000.0
    active_checkpoint = "default"

    # Model & simulator are initialized ONCE here, NOT per episode!
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd", "run")

        if cmd == "shutdown":
            break

        if cmd == "switch_checkpoint":
            t0 = time.monotonic()
            active_checkpoint = str(req.get("checkpoint_id", "default"))
            time.sleep(0.02)  # Simulate warm weight hot-swap without restarting simulator!
            print(
                json.dumps(
                    {
                        "type": "switch_ack",
                        "checkpoint_id": active_checkpoint,
                        "reload_s": round(time.monotonic() - t0, 4),
                    }
                ),
                flush=True,
            )
            continue

        item_id = str(req["item_id"])
        group_id = str(req["group_id"])
        seed = int(req.get("policy_seed", 0))
        max_steps = int(req.get("max_steps") or 520)

        # Deterministic per-episode RNG driven by canonical `policy_seed` -> 0.0% speculative bias.
        rng = random.Random(seed)
        ck_bonus = 0.20 if "best" in active_checkpoint else (-0.15 if "early" in active_checkpoint else 0.0)
        base_sr = max(0.05, min(0.95, 0.55 + (abs(hash(group_id)) % 3) * 0.15 + ck_bonus))
        success = rng.random() < base_sr
        target_steps = int(rng.uniform(110, 220)) if success else max_steps

        t0 = time.monotonic()
        chunks = 4
        for c in range(1, chunks + 1):
            cur_step = min(target_steps, int(target_steps * c / chunks))
            time.sleep((target_steps / chunks) * step_s * slow_factor)
            if cur_step < target_steps:
                print(
                    json.dumps(
                        {
                            "type": "progress",
                            "item_id": item_id,
                            "step": cur_step,
                            "max_steps": max_steps,
                        }
                    ),
                    flush=True,
                )

        elapsed_s = time.monotonic() - t0
        print(
            json.dumps(
                {
                    "type": "result",
                    "item_id": item_id,
                    "success": success,
                    "steps": target_steps,
                    "max_steps": max_steps,
                    "progress": 1.0 if success else round(rng.uniform(0.2, 0.65), 3),
                    "elapsed_s": round(elapsed_s, 4),
                    "metrics": {"gpu": gpu_id, "checkpoint": active_checkpoint},
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
