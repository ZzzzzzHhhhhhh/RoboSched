"""Choose among complete execution recipes on disjoint, paired initial states.

The first entry is the reference. Reject a candidate after any discrepancy.
Malformed, incomplete and incomparable programs produce no recommendation.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from math import fsum
from pathlib import Path

import bench
import sequence
from compare import read_run, require

DEFAULTS = dict(lp_threads=2, mesh_passes="combined", controller="stock",
                input_stage="serial", batch_order="fifo")
FIELDS = {"name", "simulation", "scheduler", "workers"}
OPTIONS = (*sorted(FIELDS - {"name"}), *DEFAULTS)


def normalize(recipes):
    from robosched.core.affinity import AFFINITY_TAILS

    require(type(recipes) is list and len(recipes) >= 2, "Supply a reference and at least one candidate")
    entries = []
    defaults = DEFAULTS.copy()
    if any(isinstance(r, dict) and "worker_nice" in r for r in recipes):
        defaults["worker_nice"] = 0
    if any(isinstance(r, dict) and "input_layout" in r for r in recipes):
        defaults["input_layout"] = "original"
    for r in recipes:
        require(type(r) is dict and FIELDS <= r.keys() <= FIELDS | defaults.keys(), "Unexpected recipe keys")
        require(isinstance(r["name"], str) and re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,43}", r["name"]),
                "Unsafe or invalid recipe name")
        row = defaults | r
        require(row["scheduler"] in ("fifo", *AFFINITY_TAILS), "Invalid scheduler")
        require(row["mesh_passes"] in ("combined", "separate"), "Only combined and separate are eligible")
        require(row["simulation"] == "optimized" or
                (row["mesh_passes"] == "combined" and row["controller"] == "stock"),
                "Custom rendering and control reads require optimized simulation")
        entries.append(row)
    sequence.validate([dict(entry, episodes=1) for entry in entries])
    require(len({signature(entry) for entry in entries}) == len(entries), "Repeated execution settings")
    ref = entries[0]
    require(ref["simulation"] in ("fresh", "cached") and ref["scheduler"] == "split"
            and ref.get("input_layout", "original") == "original"
            and ref["input_stage"] == "serial" and ref["batch_order"] == "fifo",
            "Use a serial split fresh or cached reference with default request order")
    return entries


def signature(item):
    return tuple(item[k] for k in OPTIONS) + (item.get("worker_nice", 0), item.get("input_layout", "original"))


def plan(recipes, start, episodes, rounds):
    entries = normalize(recipes)
    end = start + episodes * rounds
    require(type(rounds) is int and rounds >= 2 and type(episodes) is int and episodes > 0
            and type(start) is int and 0 <= start < end <= 50 and end - start < 50,
            "Leave one initial state for startup and at least two independent blocks")
    startup = dict(entries[0], name="startup", workers=min(entries[0]["workers"], 8),
                   tasks="0-7", episodes=1, episode_start=49 if end <= 49 else 0)
    jobs = [startup]
    n = len(entries)
    for i in range(rounds):
        # For complete rotations use a balanced Latin square. For a short
        # calibration alternate each order with its reverse.
        if rounds % n == 0 and (n % 2 == 0 or rounds % (2*n) == 0):
            offsets = [(j+1)//2 if j % 2 else -j//2 for j in range(n)]
            indices = [(i+j) % n for j in offsets]
            if n % 2 and (i // n) % 2:
                indices.reverse()
        else:
            indices = [(i//2+j) % n for j in range(n)]
            if i % 2:
                indices.reverse()
        for pos in indices:
            row = entries[pos]
            jobs.append(dict(row, name=f"b{i}{row['name']}", episodes=episodes,
                             episode_start=start+i*episodes))
    return sequence.validate(jobs)


def rank(recipes, blocks, tolerance_pct=0.0):
    entries = normalize(recipes)
    names = [entry["name"] for entry in entries]
    require(len(blocks) >= 2 and all(set(b) == set(names) for b in blocks), "Incomplete timing blocks")
    require(math.isfinite(tolerance_pct) and tolerance_pct >= 0, "Invalid time margin")
    for b in blocks:
        for item in b.values():
            require(all(math.isfinite(item[k]) and item[k] > 0 for k in ("seconds", "cpu_s"))
                    and type(item["exact"]) is bool, "Malformed or missing measurements")
        require(b[names[0]]["exact"], "Reference does not verify")
    # Built-in sum changed its float algorithm between Python 3.10 and 3.12.
    # Rechecking a sealed calibration must produce the same ranking and totals.
    baseline = fsum(b[names[0]]["seconds"] for b in blocks)
    rows = []
    for i, name in enumerate(names):
        times = [b[name]["seconds"] for b in blocks]
        failed = [j for j, b in enumerate(blocks) if not b[name]["exact"]]
        total = fsum(times)
        rows.append(dict(name=name, index=i, seconds=total, block_seconds=times,
                         cpu_s=fsum(b[name]["cpu_s"] for b in blocks), failed_blocks=failed,
                         speedup=None if failed else baseline / total,
                         wins=None if failed else sum(b[name]["seconds"] < b[names[0]]["seconds"] for b in blocks)))
    accepted = [r for r in rows if not r["failed_blocks"]]
    fastest = min(r["seconds"] for r in accepted)
    eligible = [r for r in accepted if r["seconds"] <= fastest * (1 + tolerance_pct / 100)]
    chosen = min(eligible, key=lambda r: (r["cpu_s"], r["seconds"], r["index"]))
    entry = entries[chosen["index"]]
    flags = [v for k in OPTIONS for v in ("--"+k.replace("_", "-"), str(entry[k]))]
    if "worker_nice" in entry:
        flags.extend(["--worker-nice", str(entry["worker_nice"])])
    if "input_layout" in entry:
        flags.extend(["--input-layout", entry["input_layout"], "--audit-model-inputs"])
    return dict(reference=names[0], selected=chosen["name"], recipe=entry, recommended_flags=flags,
                time_margin_pct=tolerance_pct, candidates=rows)


def summarize(folder: Path, recipes, tolerance_pct=0.0):
    from robosched.cli.pairs import audit_pairs

    entries = normalize(recipes)
    names = {signature(entry): entry["name"] for entry in entries}
    ref = entries[0]["name"]
    jobs, program = sequence.inspect(folder)
    require(jobs[0]["name"] == "startup" and not program["restart"] and program["loads"] == 1,
            "Use one resident model and a separate startup job")
    blocks = defaultdict(dict)
    common = library = None
    for job in jobs[1:]:
        root = folder / job["name"]
        cfg, tree, q, row = read_run(root)
        args, proto = cfg["args"], cfg["protocol"]
        require(proto.get("state_audit") == "mjSTATE_INTEGRATION-v1"
                and proto.get("exchange_audit") == "bidirectional-sha256-v1"
                and proto.get("assets_sha256"), "Require asset, state and bidirectional exchange audits")
        profile = job.get("simulation")
        values = dict(args, scheduler=row["rule"], simulation=profile)
        name = names.get(signature(values))
        start = args.pop("episode_start")
        require(name and name not in blocks[start], "Unexpected or duplicate condition")
        require(proto.pop("episode_start") == start, "Inconsistent start")
        for k, v in bench.simulation_settings(profile, args["suite"]).items():
            require(args.pop(k) == v, "Simulation profile mismatch")
        for k in ("workers", *DEFAULTS):
            args.pop(k)
        if "worker_nice" in entries[0]:
            args.pop("worker_nice")
        if "input_layout" in entries[0]:
            require(args["audit_model_inputs"], "Input layout selection requires --audit-model-inputs")
            args.pop("input_layout")
        pair = args.pop("pass_library"), args.pop("pass_sha256")
        if values["mesh_passes"] == "separate":
            require(all(pair) and library in (None, pair), "Use a single identified pass library")
            library = pair
        else:
            require(pair == (None, None), "Unexpected pass library")
        if common is None:
            common = cfg
        require(common == cfg, "Uncontrolled change in protocol, service settings or hardware")
        blocks[start][name] = dict(tree=tree, queries=q, seconds=row["seconds"],
                                   cpu_s=json.loads((root/"timing.json").read_text())["job_cpu_s"])
    require(common is not None, "No measurements")
    count = common["args"]["episodes"]
    warm = set(range(jobs[0].get("episode_start", 0),
                     jobs[0].get("episode_start", 0)+jobs[0]["episodes"]))
    end = checked = 0
    for start, table in sorted(blocks.items()):
        require(start >= end and warm.isdisjoint(range(start, start+count)), "Overlapping blocks or warm-up")
        end = start + count
        require(table.keys() == set(names.values()), "Incomplete block")
        base = table[ref]
        for item in table.values():
            proof = audit_pairs(base["tree"], item["tree"])
            require(proof["protocol_ids_match"] and proof["trajectory_pairs"] ==
                    len(base["queries"]) == len(item["queries"]), "Incomparable workloads or missing coverage")
            item["exact"] = proof["trajectory_verified"] and base["queries"] == item["queries"]
            checked += int(item is not base)
    result = rank(entries, [blocks[i] for i in sorted(blocks)], tolerance_pct)
    if result["recipe"]["mesh_passes"] == "separate":
        result["pass_sha256"] = library[1]
        result["recommended_flags"].extend(["--pass-library", library[0]])
    return dict(**result, program=program, block_first=sorted(blocks), episodes_per_task=count,
                comparisons=checked, adapter=common["args"]["adapter"], cpus=common["cpus"],
                devices=common["runtime"]["device_uuid"], assets_sha256=common["protocol"]["assets_sha256"],
                warning="Timings exclude initial model loading. Recheck on an independent manifest before use.")
