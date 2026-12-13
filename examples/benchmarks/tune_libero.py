"""Paired local GPU sweeps for RoboSched + LIBERO. Prints the plan unless --execute."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import random
import shlex
import statistics
import subprocess
import sys
import time
import threading
from pathlib import Path

# workers, batch cap, collection ms, mode, preferred encoding, enable RGB gate
CASES = {
    "baseline": (8, 8, 0, "fixed", "json", False),
    "wire": (8, 8, 0, "fixed", "msgpack", False),
    "camera": (8, 8, 0, "fixed", "msgpack", True),
    "preload": (8, 8, 0, "fixed", "msgpack", True),
    "reuse": (8, 8, 0, "fixed", "msgpack", True),
    "session": (8, 8, 0, "fixed", "msgpack", False),
    "rgb": (8, 8, 0, "fixed", "msgpack", False),
    "both": (8, 8, 0, "fixed", "msgpack", False),
    "worker8": (8, 8, 25, "fixed", "msgpack", True),
    "b4": (8, 4, 0, "fixed", "msgpack", True),
    "fixed8": (8, 8, 25, "fixed", "msgpack", True),
    "adapt8": (8, 8, 25, "adaptive", "msgpack", True),
    "k12": (12, 8, 0, "fixed", "msgpack", True),
    "k16": (16, 8, 0, "fixed", "msgpack", True),
    "fixed16": (16, 8, 25, "fixed", "msgpack", True),
    "probe16": (16, 8, 0, "fixed", "msgpack", True),
    "adapt16": (16, 8, 25, "adaptive", "msgpack", True),
    "compile8": (8, 8, 25, "fixed", "msgpack", True),
    "compile16": (16, 8, 0, "fixed", "msgpack", True),
}
ENTRY = Path(__file__).resolve().parents[1] / "roboscope_pipeline.py"


def make_command(args, directory, case, scheduler):
    k, b, delay, mode, encoding, camera = CASES[case]
    if delay:
        delay = args.wait_ms
    env = {
        "ROBOSCOPE_POLICY_ENCODING": encoding,
        "ROBOSCHED_LIBERO_PRELOAD": str(int(case in ("preload", "reuse"))),
        "ROBOSCHED_LIBERO_REUSE_MODEL": str(int(case == "reuse")),
        "ROBOSCHED_LIBERO_EGL_MATCH": str(int(getattr(args, "egl_match", False))),
        "ROBOSCHED_LIBERO_CHUNK_CAMERA": str(int(camera)),
        "ROBOSCHED_LIBERO_SESSION": str(int(case in ("session", "both", "worker8"))),
        "ROBOSCHED_LIBERO_RGB": str(int(case in ("rgb", "both", "worker8"))),
    }
    # Keep the venv's Python symlink. Resolving it may select the base interpreter.
    service = shlex.join(
        [
            str(args.policy_python.absolute()),
            str(ENTRY),
            "serve",
            "--model",
            args.model,
            "--batch-size",
            str(b),
            "--wait-ms",
            str(delay),
            "--mode",
            mode,
            "--trace-dir",
            str(directory / "timings"),
            *(["--pi05-compile"] if case.startswith("compile") else []),
        ]
    )
    command = [
        sys.executable,
        "-m",
        "robosched.cli.main",
        "run",
        "--backend",
        "roboscope",
        "--benchmark",
        "libero",
        "--suite",
        args.suite,
        "--episodes",
        str(args.episodes),
        "--checkpoint",
        str(args.checkpoint.absolute()),
        "--runtime",
        str(args.runtime.absolute()),
        "--policy",
        scheduler,
        "--eval-mode",
        "fast",
        "--start-mode",
        "barrier",
        "--speculative-mode",
        "off",
        "--budget-mode",
        "exact",
        "--policy-cmd",
        service,
        "--output-dir",
        str(directory),
    ]
    if getattr(args, "profile", False):
        command.append("--profile")
    if case == "probe16":
        command.append("--tune-concurrency")
    for i, gpu in enumerate(args.gpus):
        command += ["--node", f"node{i}:{gpu}:{k}:1"]
    return env, command


def read_result(directory, case, n_gpus):
    summary = json.loads((directory / "summary.json").read_text())
    if (
        not summary["integrity"]["coverage_verified"]
        or summary["pruned_items"]
        or summary["speculative_launches"]
        or summary["resumed_items"]
    ):
        raise ValueError(f"{directory} is not a fresh complete exact run")
    records = json.loads((directory / "records.json").read_text())
    index = {
        (r["item_id"], r["record_id"]): (r["success"], r["steps"]) for r in records
    }
    if (
        not index
        or len(index) != len(records)
        or len(index) != summary["total_episodes"]
    ):
        raise ValueError(f"Duplicate or missing records in {directory}")
    with (directory / "completed.jsonl").open() as wal:
        meta = [json.loads(line)["result"]["metadata"] for line in wal]
    *_, encoding, camera = CASES[case]
    if len(meta) != summary["total_items"] or any(
        m.get("policy_encoding") != encoding
        or m.get("chunk_camera_rendering") != camera
        for m in meta
    ):
        raise ValueError(
            f"Unverified worker settings or incomplete metadata in {directory}"
        )
    skipped = sum(m["camera_renders_skipped"] for m in meta)
    if camera and not skipped:
        raise ValueError(f"No intermediate renders skipped in {directory}")
    traces = sorted((directory / "timings").glob("batches-*.jsonl"))
    if len(traces) != n_gpus:
        raise ValueError(f"Expected one timing file per GPU in {directory}")
    calls = items = full_calls = policy_ms = span_ms = 0
    turns = []
    for path in traces:
        with path.open() as f:
            rows = [json.loads(line) for line in f]
        if not rows:
            raise ValueError(f"Empty trace {path}")
        calls += len(rows)
        items += sum(r["b"] for r in rows)
        for r in rows:
            full_calls += int(r["b"] == r["cap"])
            turns.extend(r["returns_ms"])
            policy_ms += r["policy_ms"]
            span_ms += r["policy_ms"] + (r["gap_ms"] or 0.0)
    fields = (
        "total_episodes",
        "successes",
        "success_rate",
        "total_steps",
        "makespan_s",
        "wall_total_s",
        "aggregate_steps_per_s",
        "tail_idle_ratio",
        "task_switches_total",
    )
    metrics = {k: summary[k] for k in fields}
    metrics.update(
        mean_b=items / calls,
        full_calls=full_calls,
        policy_calls=calls,
        requests=items,
        median_return_ms=statistics.median(turns) if turns else None,
        policy_fraction=policy_ms / span_ms,
        skipped_renders=skipped,
        inference_wait_worker_s=sum(m["inference_wait_s"] for m in meta),
    )
    return index, metrics


def compare(base, actual):
    if base.keys() != actual.keys():
        raise ValueError("Episode identities differ between paired configurations")
    return {
        "different_success": sum(base[k][0] != v[0] for k, v in actual.items()),
        "different_length": sum(base[k][1] != v[1] for k, v in actual.items()),
    }


def run_measured(cmd, env, gpus):
    from robosched.runtime.autosizer import probe_local_gpus

    stop = threading.Event()
    readings = []

    def sample():
        while not stop.is_set():
            values = {p.index: p.free_gib for p in probe_local_gpus()}
            if all(str(i) in values for i in gpus):
                readings.append(min(values[str(i)] for i in gpus))
            stop.wait(1.0)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        start = time.monotonic()
        subprocess.run(cmd, env={**os.environ, **env}, check=True)
        elapsed = time.monotonic() - start
    finally:
        stop.set()
        thread.join()
    return elapsed, min(readings, default=None), len(readings)


def recommend(rows, reference, reserve_gib=0.0):
    """Conservative paired timing screen. Confirm on independent trials before deployment."""
    groups = {}
    for row in rows:
        groups.setdefault((row["case"], row["scheduler"]), []).append(row)
    if reference not in groups:
        raise ValueError("missing reference")
    ref_ids = {r["repeat"] for r in groups[reference]}
    if len(ref_ids) != len(groups[reference]):
        raise ValueError("duplicate reference")
    ranking = []
    for key, group in groups.items():
        case, scheduler = key
        reasons = []
        if len(group) != len(ref_ids) or {r["repeat"] for r in group} != ref_ids:
            reasons.append("unpaired")
        if any(r["different_success"] or r["different_length"] for r in group):
            reasons.append("terminal_drift")
        if reserve_gib and any(
            r.get("sampled_free_gib") is None or r["sampled_free_gib"] < reserve_gib
            for r in group
        ):
            reasons.append("memory_headroom_unverified")
        if case == "reuse":
            # Even one changed RGB value can affect a closed-loop action. Result
            # summaries do not include step-level action or observation hashes.
            reasons.append("requires_trajectory_audit")
        if case.startswith("compile") and not all(r["full_calls"] for r in group):
            reasons.append("no_compiled_calls")
        if key != reference:
            if len(group) < 3:
                reasons.append("need_three_repeats")
            if min(r["paired_process_speedup"] for r in group) < 1.02:
                reasons.append("inconsistent_or_small_gain")
        ranking.append(
            dict(
                case=case,
                scheduler=scheduler,
                excluded=reasons,
                median_s=statistics.median(r["process_s"] for r in group),
                paired_ratio=statistics.median(
                    r["paired_process_speedup"] for r in group
                ),
            )
        )
    ranking.sort(key=lambda r: r["median_s"])
    chosen = next((r for r in ranking if not r["excluded"]), None)
    return dict(
        chosen=chosen,
        ranking=ranking,
        reference=list(reference),
        verification="terminal screen only. Confirm actions and timing on held-out trials.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("checkpoint", "runtime", "policy-python", "out"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--model", choices=("pi05", "groot"), required=True)
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--episodes", type=int, default=10, help="Trials per task")
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument(
        "--wait-ms", type=float, default=25.0, help="Collection cap in waiting cases"
    )
    p.add_argument(
        "--cases",
        nargs="+",
        choices=list(CASES),
        default=["baseline", "wire", "camera", "k12", "k16", "fixed16", "adapt16"],
    )
    p.add_argument(
        "--schedulers",
        nargs="+",
        choices=("central_fifo", "central_lpt", "cost_aware_rebalance"),
        default=["central_fifo"],
    )
    p.add_argument(
        "--max-workers", type=int, help="Total worker limit across the requested GPUs"
    )
    p.add_argument(
        "--reserve-gib",
        type=float,
        default=0,
        help="Sampled free VRAM required for a recommendation",
    )
    p.add_argument("--profile", action="store_true", help="Collect host timings for every run")
    p.add_argument("--execute", action="store_true", help="Run local jobs sequentially")
    p.add_argument("--egl-match", action="store_true", help="Match EGL to CUDA in all cases")
    args = p.parse_args()
    if "reuse" in args.cases and args.suite != "libero_goal":
        p.error("The experimental reuse case requires libero_goal")
    if args.model != "pi05" and any(case.startswith("compile") for case in args.cases):
        p.error("Compile probes currently require --model pi05")
    if not math.isfinite(args.wait_ms) or args.wait_ms < 0:
        p.error("Use a finite nonnegative collection cap")
    if min(args.gpus) < 0 or args.repeats < 1 or not 1 <= args.episodes <= 50:
        p.error("Use nonnegative GPU IDs, positive repeats and 1..50 trials per task")
    if any(len(xs) != len(set(xs)) for xs in [args.gpus, args.cases, args.schedulers]):
        p.error("Duplicate GPU, case or scheduler")
    if not math.isfinite(args.reserve_gib) or args.reserve_gib < 0:
        p.error("Use a finite nonnegative VRAM reserve")
    if args.max_workers is not None:
        args.cases = [
            c for c in args.cases if CASES[c][0] * len(args.gpus) <= args.max_workers
        ]
        if not args.cases:
            p.error("All cases exceed --max-workers")
    root = args.out.absolute()
    if args.execute:
        root.mkdir(parents=True, exist_ok=False)
        (root / "plan.json").write_text(json.dumps(vars(args), indent=2, default=str))
    pairs = list(itertools.product(args.cases, args.schedulers))
    reference = pairs[0]
    rng = random.Random(42)
    all_rows = []
    for r in range(args.repeats):
        rng.shuffle(pairs)
        results = {}
        for case, scheduler in pairs:
            directory = root / f"r{r:02d}-{case}-{scheduler}"
            env, cmd = make_command(args, directory, case, scheduler)
            print(
                " ".join(f"{k}={v}" for k, v in env.items()),
                shlex.join(cmd),
                flush=True,
            )
            if args.execute:
                elapsed, headroom, samples = run_measured(cmd, env, args.gpus)
                index, metrics = read_result(directory, case, len(args.gpus))
                metrics.update(
                    process_s=elapsed, sampled_free_gib=headroom, gpu_samples=samples
                )
                if case.startswith("compile") and not metrics["full_calls"]:
                    print("No full batches used the compiled sampler", directory)
                results[case, scheduler] = index, metrics
        if not args.execute:
            continue
        base, base_metrics = results[reference]
        for (case, scheduler), (idx, metrics) in results.items():
            all_rows.append(
                {
                    "repeat": r,
                    "case": case,
                    "scheduler": scheduler,
                    **metrics,
                    **compare(base, idx),
                    "paired_process_speedup": base_metrics["process_s"]
                    / metrics["process_s"],
                }
            )
        with (root / "pairs.csv").open("w", newline="") as out:
            w = csv.DictWriter(out, list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)
    if args.execute:
        decision = recommend(all_rows, reference, args.reserve_gib)
        chosen = decision["chosen"]
        if chosen:
            env, cmd = make_command(
                args, root / "confirmation", chosen["case"], chosen["scheduler"]
            )
            decision.update(environment=env, argv=cmd)
        (root / "recommendation.json").write_text(json.dumps(decision, indent=2) + "\n")
        print("Timing screen", chosen)


if __name__ == "__main__":
    main()
