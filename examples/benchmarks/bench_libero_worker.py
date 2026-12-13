"""LIBERO worker IPC ablations on synthetic images and a timed policy. No GPU."""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import bench_roboscope_pipeline as bench
import numpy as np

from robosched.backends.libero_session import worker_options


def loop(path, encoding, start, worker_id, jobs, chunks, k, h, think_ms, *, mode):
    from roboscope_kit.runtime.benchmarks.libero import worker

    os.environ["ROBOSCOPE_POLICY_ENCODING"] = encoding
    with worker_options(
        worker, reuse=mode in ("session", "both"), rgb=mode in ("rgb", "both")
    ):
        q = worker.PolicyActionQueue(path)
        with bench.PolicyClient(path, encoding=encoding) as client:
            client.health()
            assert client.encoding == encoding
        rng = np.random.default_rng(worker_id)
        frame = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        wrist = frame.copy()
        raw = {
            "agentview_image": frame,
            "robot0_eye_in_hand_image": wrist,
            **{
                "robot0_" + key: np.zeros(n, dtype=np.float32)
                for key, n in (
                    ("eef_pos", 3),
                    ("eef_quat", 4),
                    ("gripper_qpos", 2),
                    ("joint_pos", 7),
                )
            },
        }
        raw["robot0_eef_quat"][-1] = 1
        start.wait()
        before = time.perf_counter()
        for job in range(worker_id, jobs, k):
            q.reset(bench.EpisodeContext(f"rollout-{job}", "task-0"))
            frame[-1, -1, 0] = job
            for chunk in range(chunks):
                wrist[-1, -1, 0] = chunk
                for j in range(h):
                    a = q.step(raw, "test", chunk * h + j)
                    if (
                        a.shape != (7,)
                        or a[0] != job / 256
                        or a[1] != chunk / 256
                        or q.last_inferred != (j == 0)
                        or q.encoding != encoding
                    ):
                        raise AssertionError("wrong channel, step, episode or encoding")
                if think_ms:
                    time.sleep(
                        think_ms * (0.8 + 0.04 * ((job * 7 + chunk * 3) % 11)) / 1000
                    )
            q.end_episode()
        return before, time.perf_counter()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument(
        "--collection",
        action="store_true",
        help="Compare collection windows under simulated service",
    )
    args = p.parse_args()
    ctx = mp.get_context("spawn")
    rng = random.Random(4437)
    with (
        args.output.open("x", newline="") as out,
        ctx.Manager() as manager,
        ProcessPoolExecutor(8, mp_context=ctx) as pool,
    ):
        w = None
        for trial in range(args.repeats):
            cases = [
                (k, scale, think_ms, mode)
                for k, scale, think_ms in ((1, 0, 0), (8, 0, 0), (8, 0.05, 5))
                for mode in ("base", "session", "rgb", "both")
            ]
            cases = [(*c, "fixed", 0) for c in cases]
            if args.collection:
                cases = [
                    (8, 0.05, 5, m, algorithm, ms)
                    for m, algorithm, ms in (
                        ("base", "fixed", 0),
                        ("base", "fixed", 25),
                        ("both", "fixed", 25),
                        ("both", "adaptive", 25),
                    )
                ]
            rng.shuffle(cases)
            for k, scale, think_ms, mode, collection, ms in cases:
                bench._worker = partial(loop, mode=mode)
                r = bench.measure(
                    pool,
                    manager,
                    "pi05_a100_80g",
                    scale,
                    16,
                    20,
                    k,
                    think_ms,
                    collection,
                    ms,
                    "msgpack",
                )
                row = dict(
                    trial=trial, k=k, scale=scale, think=think_ms, mode=mode, **r
                )
                if args.collection:
                    row.update(collection=collection, wait_ms=ms)
                if w is None:
                    w = csv.DictWriter(out, row.keys())
                    w.writeheader()
                w.writerow(row)
                out.flush()
            print("trial", trial, flush=True)


if __name__ == "__main__":
    main()
