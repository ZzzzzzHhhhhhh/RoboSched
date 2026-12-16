"""Select a LIBERO execution configuration from complete, paired timing blocks.

One resident model, a separate warm-up job and a reference in every block.
Use a grid of widths and rules, or supply complete execution recipes.
Validate the choice on independent work before deployment.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import bench
import sequence
from compare import compare, read_run, require


def plan(widths, rules, start, episodes, rounds, anchor):
    from robosched.core.affinity import AFFINITY_TAILS

    choices = [("fresh", "split", anchor), ("cached", "split", anchor)]
    require(widths and rules and len(set(widths)) == len(widths) and len(set(rules)) == len(rules),
            "Specify distinct widths and distinct rules")
    require(all(type(k) is int and k > 0 for k in [*widths, anchor]), "Invalid worker limit")
    require(set(rules) <= {"fifo", *AFFINITY_TAILS}, "Unknown scheduling rule")
    end = start + rounds * episodes
    require(rounds >= 2 and rounds % 2 == 0 and episodes > 0 and 0 <= start < end <= 50 and end - start < 50,
            "Use an even number of disjoint blocks and leave one initial state for startup")
    choices.extend(("optimized", rule, k) for rule in rules for k in widths)
    jobs = [dict(name="startup", scheduler="split", simulation="cached", workers=min(anchor, 8),
                 tasks="0-7", episodes=1, episode_start=49 if end <= 49 else 0)]
    for i in range(rounds):
        pos = (i // 2) % len(choices)
        ordered = choices[pos:] + choices[:pos]
        if i % 2:
            ordered.reverse()
        for profile, rule, k in ordered:
            jobs.append(dict(name=f"block{i+1}-{profile}-{rule}-{k}", scheduler=rule,
                             simulation=profile, workers=k, episode_start=start + i * episodes,
                             episodes=episodes))
    return sequence.validate(jobs)


def rank(blocks, tolerance_pct=0.0):
    """Minimize elapsed sum. Optionally trade a declared time margin for CPU."""
    require(math.isfinite(tolerance_pct) and tolerance_pct >= 0, "Invalid time margin")
    require(len(blocks) >= 2, "Measure at least two blocks")
    keys = set(blocks[0])
    require(keys and all(set(b) == keys for b in blocks), "Missing candidate in a block")
    anchors = [k for k in keys if k[:2] == ("fresh", "split")]
    require(len(anchors) == 1, "Require a single fresh reference")
    for b in blocks:
        for row in b.values():
            require(all(math.isfinite(row[f]) and row[f] > 0 for f in
                        ("seconds", "cpu_s", "queries", "calls", "batch"))
                    and row["queries"] <= row["calls"] * row["batch"], "Invalid measurement")
    baseline = math.fsum(b[anchors[0]]["seconds"] for b in blocks)
    results = []
    for key in sorted(keys):
        profile, rule, k = key
        times = [b[key]["seconds"] for b in blocks]
        total = math.fsum(times)
        results.append(dict(
            simulation=profile, scheduler=rule, workers=k, seconds=total, block_seconds=times,
            cpu_s=math.fsum(b[key]["cpu_s"] for b in blocks), speedup_over_fresh=baseline/total,
            fill=sum(b[key]["queries"] for b in blocks) /
                 sum(b[key]["calls"] * b[key]["batch"] for b in blocks),
            worst_ratio_to_block_best=max(b[key]["seconds"]/min(r["seconds"] for r in b.values())
                                          for b in blocks),
            faster_than_fresh=sum(b[key]["seconds"] < b[anchors[0]]["seconds"] for b in blocks),
        ))
    results.sort(key=lambda r: (r["seconds"], r["cpu_s"], r["workers"]))
    limit = results[0]["seconds"] * (1 + tolerance_pct / 100)
    best = min((r for r in results if r["seconds"] <= limit),
               key=lambda r: (r["cpu_s"], r["seconds"], r["workers"]))
    flags = ["--simulation", best["simulation"], "--scheduler", best["scheduler"],
             "--workers", str(best["workers"])]
    return dict(recommended_flags=flags, time_margin_pct=tolerance_pct, candidates=results)


def summarize(folder, tolerance_pct=0.0):
    jobs, program = sequence.inspect(folder)
    require(jobs[0]["name"] == "startup" and not program["restart"] and program["loads"] == 1,
            "Require one resident model and a separate startup job")
    blocks, info = defaultdict(dict), []
    anchor_cfg = None
    for job in jobs[1:]:
        p = folder / job["name"]
        cfg, _, q, row = read_run(p)
        args = cfg["args"]
        profile = job.get("simulation")
        require(profile in bench.SIMULATIONS, "Only jobs with explicit simulation profiles can be tuned")
        arm = profile, row["rule"], args["workers"]
        start = args["episode_start"]
        require(arm not in blocks[start], "Repeated condition in one block")
        blocks[start][arm] = dict(
            path=p, seconds=row["seconds"], queries=row["queries"], batch=args["batch"], calls=row["calls"],
            cpu_s=json.loads((p/"timing.json").read_text())["job_cpu_s"], count=len(q),
        )
        # Check that task sets, model, resources, wait settings, etc. remain
        # identical even between blocks whose numerical protocols differ by index.
        for key in bench.simulation_settings(profile, args["suite"]):
            args.pop(key)
        args.pop("workers")
        args.pop("episode_start")
        cfg["protocol"].pop("episode_start")
        if anchor_cfg is None:
            anchor_cfg = cfg
        require(cfg == anchor_cfg, "Mixed workloads, resources or service settings")
    require(anchor_cfg is not None, "No timing blocks")
    count = anchor_cfg["args"]["episodes"]
    previous_end = 0
    checked = 0
    for start, table in sorted(blocks.items()):
        require(start >= previous_end, "Overlapping evaluation blocks")
        previous_end = start + count
        require(not start <= jobs[0]["episode_start"] < previous_end, "Warm-up overlaps a timing block")
        anchors = [r for k, r in table.items() if k[:2] == ("fresh", "split")]
        require(len(anchors) == 1 and len(table) > 1, "A fresh reference and candidate are required")
        ref = anchors[0]
        for row in table.values():
            if row is ref:
                continue
            result = compare(ref["path"], row["path"], include_workers=True, include_simulation=True)
            require(result["matched"] == ref["count"] == row["count"], "Unmatched cases")
            checked += 1
        info.append(dict(first=start, episodes_per_task=count, cases=ref["count"]))
    ranked = rank([blocks[i] for i in sorted(blocks)], tolerance_pct)
    settings = anchor_cfg["args"]
    return dict(**ranked, blocks=info, verified_comparisons=checked, program=program,
                measured=dict(adapter=settings["adapter"], gpu=settings["gpu"], cpus=anchor_cfg["cpus"],
                              suite=settings["suite"], partition=settings.get("partition"),
                              batch=settings["batch"], assets_sha256=anchor_cfg["protocol"].get("assets_sha256")),
                warning="Job times exclude the initial shared load. Validate the choice on separate cases.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--inspect", type=Path)
    mode.add_argument("--plan-only", action="store_true")
    cli.add_argument("--widths", help="Comma-separated worker counts to measure explicitly")
    cli.add_argument("--recipes", type=Path,
                     help="JSON list of complete execution settings, first entry is the reference")
    cli.add_argument("--anchor-workers", type=int, help="Fresh and cached worker count, default first width")
    cli.add_argument("--rules", default="split", help="Comma-separated scheduler names for optimized runs")
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--episodes", type=int, default=1, help="Initial states per task per block")
    cli.add_argument("--blocks", type=int, default=2)
    cli.add_argument("--time-margin-pct", type=float, default=0,
                     help="Among candidates within this percent of the fastest, select the lowest CPU use")
    cli.add_argument("args", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    try:
        require(math.isfinite(args.time_margin_pct) and args.time_margin_pct >= 0, "Invalid time margin")
        recipe_list = None
        if args.recipes:
            import recipes

            require(not args.widths and args.anchor_workers is None and args.rules == "split",
                    "Leave worker count and scheduling to the recipes")
            recipe_list = recipes.normalize(json.loads(args.recipes.read_text()))

        def report_for(path):
            if recipe_list:
                return recipes.summarize(path, recipe_list, args.time_margin_pct)
            return summarize(path, args.time_margin_pct)

        if args.inspect:
            require(not args.args, "Use --inspect with a saved program only")
            print(json.dumps(report_for(args.inspect), indent=2, allow_nan=False))
            return
        if recipe_list:
            jobs = recipes.plan(recipe_list, args.first, args.episodes, args.blocks)
        else:
            require(args.widths, "Specify --widths with positive worker counts or supply --recipes")
            widths = list(map(int, args.widths.split(",")))
            anchor = widths[0] if args.anchor_workers is None else args.anchor_workers
            jobs = plan(widths, args.rules.split(","), args.first, args.episodes, args.blocks, anchor)
        spec = json.dumps(jobs, indent=2)
        if args.plan_only:
            print(spec)
            return
        common = args.args[1:]
        reserved = {"--episodes", "--episode-start", "--scheduler", "--workers", "--simulation",
                    "--out", "--preload", "--fresh-reset", "--reuse-layouts", "--cull-meshes",
                    "--share-models", "--fast-physics", "--reference-runtime", "--single-build"}
        if recipe_list:
            reserved.update("--"+key.replace("_", "-") for key in (*recipes.DEFAULTS, "worker_nice"))
            shared = {v.split("=")[0] for v in common}
            require("--fingerprint-assets" in shared, "Recipe selection requires --fingerprint-assets")
            if any(r["mesh_passes"] == "separate" for r in recipe_list):
                require("--pass-library" in shared, "Supply a trusted --pass-library for separate passes")
        require(args.args[:1] == ["--"] and not any(v.split("=")[0] in reserved for v in common),
                "Pass shared benchmark arguments after --. Leave simulation, worker count and jobs to the tuner")
        out = args.out.absolute()
        out.parent.mkdir(parents=True, exist_ok=True)
        def file(ext):
            return out.with_name(out.name + ext)

        require(not any(file(ext).exists() for ext in ("", ".wall", ".plan.json", ".report.json")),
                "Use a new output path")
        with file(".plan.json").open("x") as f:
            f.write(spec)
        t = time.monotonic()
        subprocess.run([sys.executable, sequence.__file__, "--plan", str(file(".plan.json")),
                        "--out", str(out), "--", *common], check=True)
        wall = time.monotonic() - t
        with file(".wall").open("x") as f:
            f.write(f"{wall:.9f}\n")
        report = json.dumps(report_for(out), indent=2, allow_nan=False)
        with file(".report.json").open("x") as f:
            f.write(report + "\n")
        print(report)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
