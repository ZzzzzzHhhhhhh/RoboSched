"""Minimal 35-line example showing how ANY custom embodied simulator plugs into RoboSched.

Run locally with zero GPUs:
  PYTHONPATH=src:examples python3 -m robosched.cli.main run \
    --backend python --python-backend custom_simulator_backend:build_backend \
    --node node0:0:4:1 --node node1:1:2:1 --node node2:2:1:1 \
    --policy cost_aware_rebalance --pilot-mode streaming \
    --output-dir /tmp/robosched_custom_demo
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

from robosched.backends.base import PythonFuncBackend
from robosched.core.types import WorkItemSpec


def build_backend(config: dict[str, Any]) -> PythonFuncBackend:
    """Factory returning a PythonFuncBackend for a custom heterogeneous-cost simulator."""
    num_tasks = int(config.get("num_tasks", 10))
    episodes = int(config.get("episodes", 4))
    time_scale = float(config.get("time_scale", 0.0005))  # seconds per simulated control step

    # Deliberately skewed task lengths (e.g., 160 to 520 steps, matching real LIBERO/RoboTwin).
    task_steps = {f"task-{t:04d}": 160 + (t * 40 if t % 2 == 0 else t * 20) for t in range(num_tasks)}

    items: list[WorkItemSpec] = []
    ordinal = 0
    for ep in range(episodes):
        for t in range(num_tasks):
            gid = f"task-{t:04d}"
            items.append(
                WorkItemSpec(
                    ordinal=ordinal,
                    item_id=f"{gid}-ep-{ep:04d}",
                    group_id=gid,
                    payload={"task_id": t, "episode": ep},
                    expected_results=1,
                )
            )
            ordinal += 1

    def run_one(item: WorkItemSpec, worker_id: int, gpu_device: str, scratch_dir: Path) -> dict[str, Any]:
        rng = random.Random(f"{item.item_id}")
        steps = int(task_steps[item.group_id] * rng.uniform(0.9, 1.1))
        # Simulate heterogeneous GPU speed by device id if desired.
        slow_mult = 1.0 + 0.35 * (int(gpu_device) % 3) if gpu_device.isdigit() else 1.0
        t0 = time.monotonic()
        time.sleep(steps * time_scale * slow_mult)
        return {
            "success": steps < 480,
            "steps": steps,
            "elapsed_s": time.monotonic() - t0,
        }

    return PythonFuncBackend(
        items=items,
        runner_fn=run_one,
        benchmark="custom_sim",
        suite="demo_skewed",
    )
