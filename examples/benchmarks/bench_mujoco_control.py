"""Check trajectory identity and tune slot count on a separate seed range."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import deque
from pathlib import Path
from statistics import median

from mujoco_control import TASKS, ControlSlots, make_items, policy

from robosched.backends.vecenv import AutoRefillVecEnvRunner


def run(env, act, count, start, overlap=0):
    pending = deque(make_items(env.task, count, start))
    results = {}

    def pull(n):
        return [pending.popleft() for _ in range(min(n, len(pending)))]

    def report(row):
        key = row["item_id"]
        if key in results:
            raise ValueError("duplicate rollout")
        record = row["records"][0]
        results[key] = {"steps": record["steps"], **record["metrics"]}

    runner = AutoRefillVecEnvRunner(
        env=env,
        act_batch_fn=act,
        pull_items_fn=pull,
        report_complete_fn=report,
        overlap_min_batch=overlap,
    )
    cpu = time.process_time()
    t = time.perf_counter()
    stats = runner.run_until_drained()
    elapsed = time.perf_counter() - t
    if pending or len(results) != count:
        raise ValueError("incomplete manifest")
    return results, {
        "seconds": elapsed,
        "cpu_seconds": time.process_time() - cpu,
        "steps": stats["total_control_steps"],
        "utilization": stats["slot_utilization"],
    }


def evaluate(task, args):
    functions = {mode: policy(task, mode) for mode in ("single", "grouped")}

    def check(engine, mode, k, start, n, overlap=0):
        env = ControlSlots(task, k, engine, args.threads, True)
        try:
            return run(env, functions[mode], n, start, overlap)[0]
        finally:
            env.close()

    def time_case(k, start, n, overlap=0, mode="grouped"):
        env = ControlSlots(task, k, "batch", args.threads, False)
        try:
            run(env, functions[mode], min(k, 8), start + n + args.episodes, overlap)
            return run(env, functions[mode], n, start, overlap)
        finally:
            env.close()

    def counts(rows, ref):
        return sum(row != ref[key] for key, row in rows.items())

    rng = random.Random(2359)
    train = args.start
    holdout = train + args.calibration
    gold = check("gym", "single", min(args.calibration, 16), train, args.calibration)
    thresholds = list(dict.fromkeys([0, *args.overlap_min_batch]))
    order = [
        (k, threshold)
        for k in dict.fromkeys(args.slots)
        for threshold in thresholds
        if threshold <= min(k, args.calibration)
    ]
    rng.shuffle(order)
    candidates = []
    for k, overlap in order:
        audit = check("batch", "grouped", k, train, args.calibration, overlap)
        mismatch = counts(audit, gold)
        row = {"slots": k, "overlap_min_batch": overlap, "mismatch": mismatch}
        if not mismatch:
            trials = []
            for _ in range(args.calibration_repeats):
                rows, stats = time_case(k, train, args.calibration, overlap)
                if any(
                    any(value != gold[key][field] for field, value in result.items())
                    for key, result in rows.items()
                ):
                    raise ValueError("calibration terminal metrics changed")
                trials.append(stats)
            row.update({field: median(s[field] for s in trials) for field in trials[0]})
            row["trials"] = trials
        candidates.append(row)
        print(task, "calibration", row, flush=True)
    allowed = [c for c in candidates if c["mismatch"] == 0]
    if not allowed:
        raise ValueError("No candidate passed calibration. Use the reference.")
    best = min(allowed, key=lambda row: row["seconds"])
    selected = (best["slots"], best["overlap_min_batch"])
    base = (args.baseline, 0)

    def label(case):
        k, threshold = case
        return f"{k}+overlap{threshold}" if threshold else k

    test_ref = check("gym", "single", min(args.episodes, 16), holdout, args.episodes)
    cases = sorted({selected, base})
    for k, overlap in cases:
        mismatch = counts(
            check("batch", "grouped", k, holdout, args.episodes, overlap), test_ref
        )
        if mismatch:
            raise ValueError(
                f"held-out trace mismatches at K={k}: {mismatch}. Use the reference."
            )
    timings = {label(case): [] for case in cases}
    for _ in range(args.repeats):
        rng.shuffle(cases)
        for k, overlap in cases:
            rows, stats = time_case(k, holdout, args.episodes, overlap)
            if any(
                any(value != test_ref[key][field] for field, value in row.items())
                for key, row in rows.items()
            ):
                raise ValueError("held-out terminal metrics changed")
            timings[label((k, overlap))].append(stats)
    med = {k: median(row["seconds"] for row in trials) for k, trials in timings.items()}
    return {
        "task": task,
        "start": train,
        "calibration": args.calibration,
        "threads": args.threads,
        "episodes": args.episodes,
        "holdout": holdout,
        "baseline": base[0],
        "candidates": candidates,
        "selected": selected[0],
        "overlap_min_batch": selected[1],
        "holdout_differences": 0,
        "trials": timings,
        "medians": med,
        "speedup": med[label(base)] / med[label(selected)],
        "reference": test_ref,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--slots", nargs="+", type=int, default=[8, 16, 32, 64])
    p.add_argument(
        "--overlap-min-batch",
        type=int,
        nargs="+",
        default=[],
        help="also compare split execution above these thresholds",
    )
    p.add_argument("--calibration-repeats", type=int, default=1)
    p.add_argument("--baseline", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--start", type=int, default=384)
    p.add_argument("--calibration", type=int, default=64)
    p.add_argument("--episodes", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if (
        min(
            *args.slots,
            args.threads,
            args.baseline,
            args.repeats,
            args.calibration_repeats,
            args.calibration,
            args.episodes,
        )
        < 1
        or args.start < 0
        or any(n < 2 for n in args.overlap_min_batch)
    ):
        p.error("Use positive counts and nonnegative starting seed")
    with args.output.open("x") as out:
        for task in args.tasks:
            result = evaluate(task, args)
            print(json.dumps(result), file=out, flush=True)
            print(
                task,
                "selected",
                result["selected"],
                "overlap_min_batch",
                result["overlap_min_batch"],
                "median seconds",
                result["medians"],
                flush=True,
            )


if __name__ == "__main__":
    main()
