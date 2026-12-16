"""Explain one single-lane job offline. No model, simulator or GPU required.

Use evaluate.py --inspect DIR --explain to include evidence verification.
This standalone command inspects a bench.py job or a sequence child only.
"""
from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import median

from compare import read_run, require
from diagnose import service
from robosched.core.call_frontier import call_frontier, work_budget
from robosched.core.chain_cost import chain_slots
from robosched.core.population import size_pool
from robosched.core.slot_work import load_floor


def counts(q, loads, clock):
    """Count calls only. No assumptions about service duration or worker latency."""
    require(q and loads and all(type(n) is int and n >= 0 for n in loads)
            and all(type(n) is int and n > 0 for n in q)
            and sum(loads) == sum(q) == clock.queries, "Mismatched chain counts")
    unlimited = chain_slots(q, clock.width)
    k = len(loads)
    limited = max(unlimited, (sum(q)+k-1)//k, load_floor(q, k)[1])
    fixed = max(unlimited, max(loads))
    require(max(q) <= max(loads) and limited <= fixed <= clock.calls,
            "Observed batch count contradicts worker or episode chains")
    return dict(unlimited_workers=unlimited, same_workers_lower_bound=limited,
                same_assignment=fixed, observed=clock.calls)


def fill_cost(clock, lower):
    """Conditional arithmetic, holding the mean lane and outer-edge costs fixed."""
    require(0 < lower <= clock.calls and clock.busy > 0, "Invalid lane time or batch count")
    edges = clock.before + clock.after
    modeled = edges + lower*clock.mean
    half = clock.outer / 2 - edges
    require(modeled > 0, "Expected positive elapsed time")
    return dict(held_edges_s=edges, held_mean_ms=clock.mean*1000, removed_idle_collect_s=clock.idle+clock.collect,
                saved_by_count_at_most_s=(clock.calls-lower)*clock.mean, best_case_s=modeled,
                ratio_ceiling=clock.outer/modeled,
                mean_ms_needed_for_2x_at_count_bound=1000*half/lower if half > 0 else None)


def scenario(loads, width, prep, execute, gap, cores, fixed_cpu, call_cpu):
    """Model the same placement using homogeneous costs, in integer microseconds."""
    workers = len(loads)
    timing = dict(replicas=1, width=width, prep=prep, execute=execute, gap=gap, overlap=True)
    need = size_pool(workers, target=Fraction(19, 20), **timing)
    s = need.spacing
    extra = prep+execute-s
    plans = call_frontier((n for n in loads if n), width, s, need.separation-s)
    priced = work_budget(plans, cores=cores, fixed_cpu=fixed_cpu, call_cpu=call_cpu, outside=extra)
    return dict(
        prep_us=prep, execute_us=execute, return_us=gap, lane_spacing_us=s,
        same_chain_interval_us=need.separation, fixed_cpu_us=fixed_cpu, per_call_cpu_us=call_cpu,
        saturated_workers=need.saturation, workers_for_95pct_of_current_pool_rate=need.workers,
        frontier_points=len(plans), fewest_calls=plans[0].calls, fewest_calls_s=(plans[0].ticks+extra)/1e6,
        fastest_calls=plans[-1].calls, fastest_s=(plans[-1].ticks+extra)/1e6,
        work_budget_calls=priced.plan.calls, work_budget_s=priced.ticks/1e6,
        work_budget_lane_s=priced.lane_ticks/1e6, work_budget_cpu_s=priced.cpu_ticks/1e6,
    )


def demands(tree, q, workers):
    loads = [0]*workers
    returns = []
    seen = set()
    for raw in (tree/"completed.jsonl").read_bytes().splitlines():
        row = json.loads(raw)["result"]
        item, worker = row["item_id"], row["worker_id"]
        require(item in q and item not in seen and type(worker) is int and 0 <= worker < workers,
                "Unknown or repeated episode or worker")
        seen.add(item)
        loads[worker] += q[item]
        spans = row["metadata"]["robosched_service"].get("return_us")
        require(type(spans) is list and len(spans) == q[item]-1
                and all(type(t) is int and t >= 0 for t in spans), "Incomplete per-episode return trace")
        returns.extend(spans)
    require(len(seen) == len(q), "Missing episode")
    return loads, returns


def analyze(path):
    checked = read_run(path)
    cfg, tree, q, _ = checked
    a = cfg["args"]
    require(len(a["checkpoints"]) == a["replicas"] == 1, "Use one frozen checkpoint and replica")
    clock = service(path, checked)
    srv = json.loads((path/"stats.json").read_bytes())["server"]
    timing = json.loads((path/"timing.json").read_bytes())
    cpu = timing["job_cpu_s"]
    batch = srv.get("batch_cpu")
    require(batch and batch["calls"] == clock.calls and type(batch["cpu_ns"]) is int
            and math.isfinite(cpu) and 0 < batch["cpu_ns"]/1e9 <= cpu+.001,
            "Need consistent job and batch-thread CPU measurements")
    cores = len(cfg["cpus"])
    require(cores > 0, "Missing CPU mask")
    loads, returns = demands(tree, q, a["workers"])
    workload = counts(list(q.values()), loads, clock)
    stages = srv.get("input_stages")

    def duration(rows, j):
        return round(1e6*median(t[j+1]-t[j] for t in rows))

    if stages:
        prep = duration(stages["timing"], 0)
        execute = duration(stages["timing"], 2)
    else:
        prep = 0
        execute = duration(srv["batch_timing"], 2)
    thread_us = batch["cpu_ns"]/1000
    model = None
    if returns and execute > 0 and prep >= 0:
        model = scenario(loads, clock.width, prep, execute, round(median(returns)), cores,
                         max(0, round(cpu*1e6-thread_us)), round(thread_us/clock.calls))
    order = dict(before_s=clock.before, idle_s=clock.idle, collecting_s=clock.collect,
                 serving_s=clock.busy, outside_s=clock.after)
    require(abs(math.fsum(order.values())-clock.outer) < 1e-4, "Incomplete wall-time partition")
    return dict(
        format="libero-capacity-v1", episodes=len(q), workers=len(loads), width=clock.width, cpus=cores,
        queries=sum(q.values()), observed_s=clock.outer, fill=clock.fill, elapsed_parts=order,
        cpu_seconds=cpu, cpu_fraction_of_mask=cpu/(cores*clock.outer), asset_check_s=timing.get("asset_check_s"),
        batch_thread_cpu_s=thread_us/1e6, involuntary_switches_per_call=batch["involuntary"]/clock.calls,
        input_overlap=bool(stages), overlapped_prep_s=stages["overlap_s"] if stages else 0.,
        calls=workload, unchanged_mean_and_edges=fill_cost(clock, workload["same_workers_lower_bound"]),
        fixed_assignment_scenario=model,
        interpretation=[
            "The count bound needs no timing model. The ratio holds mean service and both outer edges fixed.",
            "The scenario uses observed medians, no queue overhead and a common gap even across resets.",
            "Serial service includes preparation. For overlap the two stages are timed separately.",
            "Only batch-thread CPU scales with call count here. Other job CPU is held fixed.",
            "Global CPU work can overlap lane time in this relaxation. Actual contention can change both.",
            "A single run cannot establish a speedup or trajectory equivalence.",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(json.dumps(analyze(parser.parse_args().job), indent=2, allow_nan=False))
