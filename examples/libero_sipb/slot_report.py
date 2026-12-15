"""Explain the difference between steady saturation and finite worker requirements.

A scenario has equal call durations and a common return delay, including
across resets. The observed trace is used only for job sizes, placement
and optional median timings. No causal prediction of wall time is made.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from compare import read_run, require
from robosched.core.return_schedule import plan_returns
from robosched.core.slot_work import least_workers, pack_slots, slot_capacity


def packed_ranks(calls, batch, spacing, workers):
    """Capacity of uninterrupted, equally spaced service calls."""
    require(all(type(x) is int and x >= 1 for x in (calls, batch, spacing, workers)),
            "Positive call count, batch, spacing and workers required")
    full, last = divmod(calls, spacing)
    return tuple(full*min(k, spacing*batch)+min(k, last*batch) for k in range(workers+1))


def no_idle(q, batch, service, gap):
    """Interval for the minimum workers reaching the volume bound, when possible."""
    require(all(type(x) is int and x > 0 for x in (batch, service))
            and type(gap) is int and gap >= 0, "Invalid timing scenario")
    require(q and all(type(n) is int and n > 0 for n in q), "Invalid episode sizes")
    spacing = 1+(gap+service-1)//service
    calls = (sum(q)+batch-1)//batch
    ranks = packed_ranks(calls, batch, spacing, len(q))
    eligible = not slot_capacity(q, ranks).missed
    lower = upper = None
    if eligible and min(q) == max(q):
        lower = upper = least_workers(len(q), q[0], ranks)
    elif eligible:
        total = sum(q)
        for k, r in enumerate(ranks):
            if r < total:
                continue
            plan = pack_slots(q, k)
            placed, optimistic = plan.interval(ranks[:k+1])
            if not optimistic.missed and lower is None:
                lower = k
            if not placed.missed:
                upper = k
                break
        require(lower is not None and upper is not None, "Inconsistent packing interval")
    return dict(calls_by_volume=calls, spacing=spacing, steady_workers=batch*spacing,
                target_us=calls*service, attainable=eligible, min_workers_low=lower, min_workers_high=upper)


def scenario(q, loads, batch, service, gap):
    workers = len(loads)
    require(sum(q) == sum(loads) and all(type(x) is int and x >= 0 for x in loads),
            "Mismatched worker and episode totals")
    budget = no_idle(q, batch, service, gap)
    plan = pack_slots(q, workers)
    ranks = packed_ranks(budget["calls_by_volume"], batch, budget["spacing"], workers)
    placed, optimistic = plan.interval(ranks)
    assignment = slot_capacity(loads, ranks)

    def optimum(v):
        return plan_returns([x for x in v if x], batch, service, gap).ticks

    return dict(workers=workers, episodes=len(q), requests=sum(q), equal_jobs=min(q) == max(q),
                batch=batch, service_us=service, return_us=gap, **budget,
                unlimited_us=optimum(q), fixed_placement_us=optimum(loads), lpt_us=optimum(plan.loads),
                fixed_debt=assignment.missed, lpt_debt=placed.missed, min_debt_bound=optimistic.missed,
                fixed_bottleneck=assignment.bottleneck, worst_lpt_loss_bound=plan.max_loss)


def from_job(path: Path, *, service=None, gap=None, checked=None):
    cfg, tree, queries, row = read_run(path) if checked is None else checked
    a = cfg["args"]
    require(a["replicas"] == 1 and len(a["checkpoints"]) == 1, "Use one immutable policy replica")
    loads = [0]*a["workers"]
    returns = []
    for raw in (tree/"completed.jsonl").read_text().splitlines():
        result = json.loads(raw)["result"]
        w = result["worker_id"]
        require(type(w) is int and 0 <= w < len(loads), "Invalid worker ID")
        loads[w] += queries[result["item_id"]]
        returns.extend(result["metadata"]["robosched_service"].get("return_us", ()))
    server = json.loads((path/"stats.json").read_text())["server"]
    if service is None:
        trace = server["batch_timing"]
        require(len(trace) == row["calls"], "Need a complete service trace or explicit --service-us")
        service = round(median((x[3]-x[2])*1e6 for x in trace))
    if gap is None:
        require(returns and len(returns) == row["queries"]-len(queries),
                "Need a complete return trace or explicit --return-us")
        gap = round(median(returns))
    return dict(actual_calls=row["calls"], actual_seconds=row["seconds"],
                **scenario(list(queries.values()), loads, a["batch"], service, gap))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--service-us", type=int, help="Override the measured median service time")
    cli.add_argument("--return-us", type=int, help="Override the measured median simulator return time")
    args = cli.parse_args()
    try:
        print(json.dumps(dict(
            scenario=from_job(args.run, service=args.service_us, gap=args.return_us),
            warning="Homogeneous scenario only. Setup, final actions, varying durations and contention are omitted.",
        ), indent=2))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()

