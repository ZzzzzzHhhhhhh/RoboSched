"""Materialize the trusted LIBERO initialization files once per sweep.

Children only import the simulator. They receive read-only numeric arrays,
never simulator instances, policy inputs or predicted episode outcomes.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def publish(root: Path):
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[os.environ.get("EXP_SUITE", "libero_goal")]()
    records = []
    for i in range(suite.n_tasks):
        task = suite.get_task(i)
        states = np.asarray(suite.get_task_init_states(i))
        if states.ndim != 2 or states.dtype.kind != "f":
            raise ValueError("Expected numeric LIBERO state vectors")
        np.save(root / f"init{i}.npy", states, allow_pickle=False)
        records.append(
            {
                k: getattr(task, k)
                for k in ("name", "problem_folder", "bddl_file", "language")
            }
        )
    pending = root / "catalog.pending"
    pending.write_text(json.dumps(records))
    os.replace(pending, root / "catalog.json")


def receive(root: Path, timeout_s=180.0):
    until = time.monotonic() + timeout_s
    ready = root / "catalog.json"
    while not ready.is_file():
        if (root / "failed").exists() or time.monotonic() >= until:
            raise RuntimeError("Failed to load LIBERO state catalog")
        time.sleep(0.02)
    tasks = [SimpleNamespace(**row) for row in json.loads(ready.read_text())]
    states = {
        i: np.load(root / f"init{i}.npy", mmap_mode="r", allow_pickle=False)
        for i in range(len(tasks))
    }
    return tasks, states


if __name__ == "__main__":
    publish(Path(sys.argv[1]))
