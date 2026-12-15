"""Explain a fresh, paired single-replica LIBERO run with a complete batch trace."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from compare import compare, read_run, require
from robosched.core.chain_cost import ServiceTime, chain_slots, worker_budget


def service(path, run):
    cfg, _, _, row = run
    require(cfg["args"]["replicas"] == 1, "Use one policy replica for this analysis")
    time = json.loads((path / "timing.json").read_text())
    trace = json.loads((path / "stats.json").read_text())["server"].get("batch_timing")
    require(trace and "origin_s" in time, "This run has no complete timing trace")
    return ServiceTime.measure(
        origin=time["origin_s"], elapsed=time["total_s"], outer=row["seconds"],
        trace=trace, calls=row["calls"], queries=row["queries"], width=cfg["args"]["batch"]
    )


def describe(path, run):
    cfg, folder, queries, row = run
    clock = service(path, run)
    meta = json.loads((folder / "manifest.json").read_text())
    groups = defaultdict(list)
    for spec in meta["items"]:
        groups[spec["suite_id"]].append(queries[spec["item_id"]])
    require(len(meta["checkpoints"]) == 1, "Separate checkpoint load intervals first")
    events = sorted(json.loads(x)["t_s"] for x in (folder / "completed.jsonl").read_text().splitlines())
    n = cfg["args"]["batch"]
    return dict(
        before_open_s=clock.before, idle_s=clock.idle, collect_s=clock.collect,
        service_s=clock.busy, outside_s=clock.after,
        per_call_ms=1000 * clock.mean, empty_share_s=clock.empty_share,
        calls_floor=chain_slots(queries.values(), n),
        staged_calls_floor=sum(chain_slots(q, n) for q in groups.values()),
        longest_chain=max(queries.values()), first_result_s=events[0],
        tail_after_all_but_batch_s=(events[-1] - events[-1 - n] if len(events) > n else None),
    )


def workers(path, run):
    """Concurrent worker-seconds. Do not add them to service or wall time."""
    cfg, folder, _, _ = run
    rows = [json.loads(x)["result"] for x in (folder/"completed.jsonl").read_text().splitlines()]
    return worker_budget(rows, service(path, run), cfg["args"]["workers"])


def explain(a, b, *, include_simulation=False, include_wait=False, include_pipeline=False,
            include_placement=False, include_workers=False):
    # Require the same full manifests and trajectories BEFORE reporting effects.
    result = compare(a, b, include_simulation=include_simulation,
                     include_wait=include_wait, include_pipeline=include_pipeline,
                     include_placement=include_placement, include_workers=include_workers)
    run_a, run_b = read_run(a), read_run(b)
    result["reference"].update(describe(a, run_a))
    result["candidate"].update(describe(b, run_b))
    for key, p, run in (("reference", a, run_a), ("candidate", b, run_b)):
        if run[0]["protocol"].get("state_audit"):
            result[key]["worker_seconds"] = workers(p, run)
    result["seconds_saved"] = service(a, run_a).savings(service(b, run_b))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--include-simulation", action="store_true")
    parser.add_argument("--include-wait", action="store_true")
    parser.add_argument("--include-pipeline", action="store_true")
    parser.add_argument("--include-placement", action="store_true")
    parser.add_argument("--include-workers", action="store_true")
    print(json.dumps(explain(**vars(parser.parse_args())), indent=2, allow_nan=False))
