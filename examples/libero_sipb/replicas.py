"""Inspect capacity under a homogeneous scenario. No changes to a live evaluator.

Use integer microseconds or fit one scenario to medians of a verified job.
Real jobs have varying times, finite tails, contention and setup costs.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
from statistics import median

from compare import read_run, require
from robosched.core.replica_frontier import certified_replica_bounds, replica_frontier
from robosched.core.replica_schedule import fastest_replica_period, fixed_partition, replica_bounds
from robosched.core.return_schedule import fastest_period


def times(path):
    cfg, folder, _, _ = read_run(path)
    require(cfg["protocol"].get("return_clock") == "reply-to-request-us-v1",
            "This trace has no per-request return intervals. Supply explicit timings")
    stats = json.loads((path / "stats.json").read_text())
    gaps = []
    for line in (folder / "completed.jsonl").read_text().splitlines():
        row = json.loads(line)["result"]
        gaps.extend(row["metadata"]["robosched_service"]["return_us"])
    service = []
    for lane in stats.get("replicas", [stats]):
        server = lane["server"]
        trace = server["batch_timing"]
        require(len(trace) == server["batches"], "Need all service calls")
        service.extend(round(1e6 * (end - start)) for _, _, start, end, _ in trace)

    def summary(xs):
        require(xs, "Insufficient timing samples")
        xs.sort()
        return dict(samples=len(xs), p10=xs[(len(xs)-1)//10], median=round(median(xs)),
                    p90=xs[(len(xs)-1)*9//10])

    return cfg["args"], dict(service_us=summary(service), return_us=summary(gaps))


def capacity(clients, replicas, batch, service, gap, *, show_pattern=False, state_limit=2048,
             precision=None, frontier=False):
    args = clients, replicas, batch, service, gap
    bound = replica_bounds(*args)
    base, extra = divmod(clients, replicas)
    balanced = [base + (i < extra) for i in range(replicas)]
    periods = [fastest_period(k, batch, service, gap) for k in balanced if k]
    even = sum(Fraction(p.requests, p.ticks) for p in periods)
    fixed, static = fixed_partition(*args)

    def hz(rate):
        return float(rate * 1_000_000)

    result = dict(workers=clients, replicas=replicas, batch=batch,
                  service_us=service, return_us=gap,
                  fixed_saturation_workers=bound.fixed_saturation,
                  flexible_saturation_workers=bound.saturation,
                  even_partition=balanced, even_queries_s=hz(even),
                  best_fixed_partition=fixed, best_fixed_queries_s=hz(static),
                  flexible_lower_queries_s=hz(bound.lower), flexible_upper_queries_s=hz(bound.upper))
    if precision is not None:
        tighter = certified_replica_bounds(*args, precision, state_limit=state_limit)
        result.update(certified_lower_queries_s=hz(tighter.lower),
                      certified_upper_queries_s=hz(tighter.upper),
                      certified_ratio_upper=float(tighter.upper / tighter.lower))
    if frontier:
        if replicas * gap % service:
            f = replica_frontier(replicas, service, gap, state_limit=state_limit)
            result.update(full_groups=f.full_groups, event_states=f.states, decision_states=f.decisions,
                          switches_in_residual_fraction=[str(v) for v in f.switches],
                          full_partial_period_us=[[p.full, p.partial, p.ticks] for p in f.patterns])
            extra = clients - batch*f.full_groups
            if 0 < extra < batch:
                busy = f.plan(batch, extra, keep_busy=True)
                best = f.plan(batch, extra)
                result.update(uninterrupted_queries_s=hz(busy.rate),
                              optimal_queries_s=hz(best.rate), ideal_ratio_to_busy=float(best.rate/busy.rate))
        else:
            result.update(full_groups=replicas * (service + gap) // service,
                          switches_in_residual_fraction=[])
    if bound.lower == bound.upper or show_pattern:
        plan = fastest_replica_period(*args, state_limit=state_limit)
        result.update(flexible_queries_s=hz(plan.rate),
                      ideal_ratio_to_even=float(plan.rate / even),
                      ideal_ratio_to_best_fixed=float(plan.rate / static))
        if show_pattern:
            result.update(period_us=plan.ticks, starts_us_and_width=plan.starts,
                          explicit_states=plan.states)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, help="Verified bench.py job directory")
    ap.add_argument("--service-us", type=int)
    ap.add_argument("--return-us", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--workers", type=int, nargs="+")
    ap.add_argument("--replicas", type=int, required=True, nargs="+")
    ap.add_argument("--show-pattern", action="store_true", help="Request an exact witness")
    ap.add_argument("--state-limit", type=int, default=2048, help="Graph budget for irregular periods")
    ap.add_argument("--frontier", action="store_true", help="Exact optimal patterns across residual occupancies")
    ap.add_argument("--precision", type=int, help="Bound the ideal rate within a factor 1 + 1/P")
    a = ap.parse_args()
    observations = None
    if a.run:
        if any(x is not None for x in (a.batch, a.service_us, a.return_us)):
            ap.error("Recorded runs supply the batch width and both timing medians")
        options, observations = times(a.run)
        a.batch = options["batch"]
        a.workers = a.workers or [options["workers"]]
        a.service_us = observations["service_us"]["median"]
        a.return_us = observations["return_us"]["median"]
    elif any(x is None for x in (a.workers, a.batch, a.service_us, a.return_us)):
        ap.error("Provide --run or explicit workers, batch, service and return times")
    estimates = [capacity(k, n, a.batch, a.service_us, a.return_us,
                          show_pattern=a.show_pattern, state_limit=a.state_limit,
                          precision=a.precision, frontier=a.frontier)
                 for k in a.workers for n in a.replicas]
    print(json.dumps(dict(assumptions="Identical replicas, uniform timings, no setup or finite tail",
                          observations=observations, scenarios=estimates), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
