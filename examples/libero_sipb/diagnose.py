"""Explain paired LIBERO runs with a complete batch trace on one host."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from compare import compare, read_run, require
from robosched.core.chain_cost import ReplicaTime, ServiceTime, chain_slots, worker_budget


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
    entries = list(map(json.loads, (folder / "completed.jsonl").read_text().splitlines()))
    events = sorted(e["t_s"] for e in entries)
    cpu = {}
    if "worker_nice" in cfg["args"]:
        thread = json.loads((path / "stats.json").read_text())["server"]["batch_cpu"]
        cpu = dict(batch_thread_cpu_s=thread["cpu_ns"] / 1e9,
                   batch_thread_preemptions=thread["involuntary"],
                   batch_thread_voluntary=thread["voluntary"],
                   episode_process_cpu_s=sum(e["result"]["metadata"]["robosched_worker_cpu"]["cpu_ns"]
                                             for e in entries) / 1e9)
    n = cfg["args"]["batch"]
    return dict(
        before_open_s=clock.before, idle_s=clock.idle, collect_s=clock.collect,
        service_s=clock.busy, outside_s=clock.after,
        per_call_ms=1000 * clock.mean, empty_share_s=clock.empty_share,
        calls_floor=chain_slots(queries.values(), n),
        staged_calls_floor=sum(chain_slots(q, n) for q in groups.values()),
        longest_chain=max(queries.values()), first_result_s=events[0],
        tail_after_all_but_batch_s=(events[-1] - events[-1 - n] if len(events) > n else None),
        **cpu,
    )


def workers(path, run):
    """Concurrent worker-seconds. Do not add them to service or wall time."""
    cfg, folder, _, _ = run
    rows = [json.loads(x)["result"] for x in (folder/"completed.jsonl").read_text().splitlines()]
    return worker_budget(rows, service(path, run), cfg["args"]["workers"])


def replica_summary(path, run):
    """Separate wall coverage from simultaneous replica work and GPU utilization."""
    cfg, folder, _, row = run
    measured = json.loads((path / "timing.json").read_text())
    stats = json.loads((path / "stats.json").read_text())
    lanes = stats.get("replicas", [stats])
    clock = ReplicaTime.measure(
        origin=measured["origin_s"], elapsed=measured["total_s"], outer=row["seconds"],
        servers=[x["server"] for x in lanes], width=cfg["args"]["batch"],
    )
    rows = [json.loads(line)["result"] for line in (folder / "completed.jsonl").read_text().splitlines()]
    route_changes = sum(x["metadata"]["robosched_routes_v1"]["changes"] for x in rows)
    return dict(
        worker_seconds=worker_budget(rows, clock, cfg["args"]["workers"]),
        before_open_s=clock.before, after_last_s=clock.after,
        active_replicas_s=clock.active, any_service_s=clock.covered,
        summed_service_s=clock.busy, route_changes=route_changes,
        replicas=[dict(device=lane["device"], queries=lane["server"]["requests"],
                       calls=lane["server"]["batches"], service_s=part.busy if part else 0.,
                       mean_s=part.mean if part else None, fill=part.fill if part else None)
                  for lane, part in zip(lanes, clock.lanes)],
    )


def explain(a, b, *, include_simulation=False, include_wait=False, include_pipeline=False,
            include_placement=False, include_workers=False, include_devices=False, include_routing=False,
            include_threads=False):
    # Require the same full manifests and trajectories BEFORE reporting effects.
    result = compare(a, b, include_simulation=include_simulation,
                     include_wait=include_wait, include_pipeline=include_pipeline,
                     include_placement=include_placement, include_workers=include_workers,
                     include_devices=include_devices, include_routing=include_routing,
                     include_threads=include_threads)
    run_a, run_b = read_run(a), read_run(b)
    if any(run[0]["args"]["replicas"] > 1 for run in (run_a, run_b)):
        left, right = replica_summary(a, run_a), replica_summary(b, run_b)
        result["reference"].update(left)
        result["candidate"].update(right)
        delta = {k: left[k] - right[k] for k in ("before_open_s", "any_service_s", "after_last_s")}
        delta["no_service_s"] = left["active_replicas_s"][0] - right["active_replicas_s"][0]
        result["seconds_saved"] = delta
        return result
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
    parser.add_argument("--include-threads", action="store_true")
    parser.add_argument("--include-devices", action="store_true")
    parser.add_argument("--include-routing", action="store_true")
    print(json.dumps(explain(**vars(parser.parse_args())), indent=2, allow_nan=False))
