"""Check two complete bench.py runs before reporting a scheduling speedup."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from robosched.cli.pairs import audit_pairs


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def read_run(path):
    def load(name):
        return json.loads((path / name).read_text())

    cfg = load("settings.json")
    timing = load("timing.json")
    stats = load("stats.json")
    args = cfg["args"]
    rule = args.pop("scheduler")
    args.pop("out")
    cfg["startup_width"] = timing["startup_width"]
    wall = float(path.with_name(path.name + ".wall").read_text().split()[0])
    require(math.isfinite(wall) and wall > 0, "Missing outer wall time")
    require(wall + 0.02 >= timing["total_s"], "Outer timer ended too early")
    d = path / "eval/continuous__libero_goal"
    summary = json.loads((d / "summary.json").read_text())
    expected = "central_fifo" if rule == "fifo" else "worker_affinity"
    require(summary["policy"] == expected, "Scheduling policy mismatch")
    manifest = json.loads((d / "manifest.json").read_text())
    digest = manifest.pop("sha256")
    require(
        digest
        == summary["manifest_sha256"]
        == hashlib.sha256(
            json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
        "Manifest digest mismatch",
    )
    if rule != "fifo":
        require(manifest["affinity_tail"] == rule, "Tail policy mismatch")
    require(
        summary["budget_mode"] == "exact"
        and summary["integrity"]["uniqueness_verified"]
        and not any(
            summary[k]
            for k in (
                "resumed_items",
                "pruned_items",
                "fault_recoveries",
                "speculative_launches",
            )
        ),
        "Incomplete or recovered run",
    )
    slots = summary["per_node"]["gpu" + str(args["gpu"])]
    require(
        slots["concurrency"] == args["workers"]
        and slots["replicas"] == args.get("replicas", 1),
        "Resource mismatch",
    )
    cfg["used_cost_cache"] = summary["used_cost_cache"]
    rows = [
        json.loads(x)["result"]
        for x in (d / "completed.jsonl").read_text().splitlines()
    ]
    metrics = [row["records"][0]["metrics"] for row in rows]
    queries = {row["item_id"]: m["queries"] for row, m in zip(rows, metrics)}
    eng = stats["engine"]
    valid = sum(queries.values())
    capacity = eng["calls"] * args["batch"]
    require(
        valid == eng["real_queries"] == timing["queries"]
        and valid + eng["padded_slots"] == capacity
        and capacity > 0,
        "Batch counters disagree",
    )
    lanes = stats.get("replicas", [stats])
    require(len(lanes) == args.get("replicas", 1), "Replica count mismatch")
    for lane in lanes:
        srv = lane["server"]
        require(
            srv["current_checkpoint"] == args["checkpoints"][-1], "Wrong checkpoint"
        )
        require(
            srv.get("adaptive_wait", False) == args.get("adaptive_wait", False),
            "Batch window mismatch",
        )
    if args.get("adaptive_wait"):
        samples = sum(x["server"].get("gap_samples", 0) for x in lanes)
        require(samples > 0 or valid == len(rows), "No within-episode timing samples")
    return (
        cfg,
        d,
        queries,
        {
            "rule": rule,
            "seconds": wall,
            "builds": sum(m["env_created"] for m in metrics),
            "calls": eng["calls"],
            "fill": round(valid / capacity, 5),
        },
    )


def compare(fifo: Path, candidate: Path):
    a, left, q1, ref = read_run(fifo)
    b, right, q2, new = read_run(candidate)
    require(ref["rule"] == "fifo", "Expected a FIFO reference")
    require(new["rule"] != "fifo", "Expected a non-FIFO candidate")
    require(a == b, "Unequal resources, startup width or evaluation settings")
    require(q1 == q2, "Per-episode query counts differ")
    audit = audit_pairs(left, right)
    require(audit["trajectory_verified"], "Trajectory or evaluation protocol mismatch")
    return {
        "matched": audit["trajectory_pairs"],
        "reference": ref,
        "candidate": new,
        "speedup": round(ref["seconds"] / new["seconds"], 5),
        "time_saved_pct": round(100 * (1 - new["seconds"] / ref["seconds"]), 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fifo", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.fifo, args.candidate), indent=2))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))
