#!/usr/bin/env python3
"""Example standalone evaluation script with ZERO RoboSched imports (`--backend cmd`).

Demonstrates how any existing simulator script (LIBERO, RoboTwin, SimplerEnv,
ManiSkill, IsaacLab, Genesis, MuJoCo, or custom RL rollout) can be parallelized
across local GPUs or cross-host SSH nodes using `robosched run --backend cmd`.

Run locally with zero GPUs:
  robosched run --backend cmd \
    --tasks pick_cube,open_drawer,stack_blocks,pour_water --episodes 5 \
    --cmd "python3 examples/cmd_eval_demo.py --task {task} --episode {episode} --out {result_json}" \
    --node fast_gpu:0:4:1 --node slow_gpu:1:1:1 \
    --output-dir runs/cmd_demo
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--step-ms", type=float, default=0.3)
    args = parser.parse_args()

    # RoboSched automatically sets CUDA_VISIBLE_DEVICES and ROBOSCHED_GPU per node.
    gpu_id = os.environ.get("ROBOSCHED_GPU", "0")
    slow_factor = 1.0 + 0.5 * (int(gpu_id) % 2) if gpu_id.isdigit() else 1.0

    rng = random.Random(f"{args.task}:{args.episode}")
    # Realistic bimodal rollout lengths: harder tasks fail and hit max_steps=300.
    base_steps = 80 + (abs(hash(args.task)) % 4) * 45
    failed = rng.random() < (0.35 if base_steps >= 170 else 0.10)
    steps = 300 if failed else int(base_steps * rng.uniform(0.85, 1.15))

    t0 = time.monotonic()
    time.sleep(steps * (args.step_ms / 1000.0) * slow_factor)
    elapsed_s = time.monotonic() - t0

    result = {
        "success": not failed,
        "steps": steps,
        "elapsed_s": round(elapsed_s, 4),
        "metrics": {"gpu": gpu_id, "task": args.task, "episode": args.episode},
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result) + "\n", encoding="utf-8")
    else:
        # Even without --out, RoboSched automatically parses the last JSON line on stdout.
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
