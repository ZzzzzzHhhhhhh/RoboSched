"""Pool independent, disjoint LIBERO requests on a single frozen policy.

Pass --separate for the reference with a barrier between requests. In both
modes a model is loaded once, the requested episodes run in full, and each
request gets its own result list. Never deduplicate a repeated measurement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import bench
import sequence
from compare import read_run, require
from robosched.cli.pairs import audit_partitions


def plans(requests):
    """Compile lists of named products or explicit triples into two equivalent plans."""
    require(type(requests) is list and requests, "Expected a nonempty request list")
    separate, joined = [], []
    for req in requests:
        require(type(req) is dict, "Expected an object for each request")
        if req.keys() == {"name", "selection"}:
            selection = req["selection"]
        else:
            require(req.keys() == {"name", "suite", "tasks", "initial"},
                    "Use name, suite, tasks and initial, or name and selection")
            tasks, initial = req["tasks"], req["initial"]
            require(type(tasks) is list and type(initial) is list
                    and 1 <= len(tasks) <= 10 and 1 <= len(initial) <= 50,
                    "Expected task and initial-state index lists")
            selection = [[req["suite"], i, j] for j in initial for i in tasks]
        bench.selection_suites(selection)
        separate.append(dict(name=req["name"], selection=selection))
        joined.extend(selection)
    return sequence.validate(separate), sequence.validate([dict(name="together", selection=joined)])


def collect(requests, folders, packed):
    """Return verified per-request results, including the time each last result was ready."""
    plan, combined = plans(requests)
    physical = combined if packed else plan
    require(len(folders) == len(physical), "Wrong number of subruns")
    owner = {tuple(key): job["name"] for job in plan for key in job["selection"]}
    basis = first = last = None
    paths, units, records = [], [], {}
    for path, job in zip(folders, physical):
        cfg, tree, queries, row = read_run(path)
        require(cfg["args"].pop("selection") == job["selection"], "Unexpected physical assignment")
        cfg["args"]["scheduler"] = row["rule"]
        if basis is None:
            basis = cfg
        require(cfg == basis, "One launch differs in policy, resources or execution settings")
        timer = json.loads((path / "timing.json").read_text())
        begin = timer["origin_s"]
        if first is None:
            first = begin
        require(last is None or last <= begin + 0.0001, "Overlapping or unordered launches")
        last = begin + timer["total_s"]
        paths.append(tree)
        units.append(dict(name=job["name"], episodes=len(queries), **row))
        items = json.loads((tree / "manifest.json").read_text())["items"]
        assignments = {s["item_id"]: s for s in items}
        for line in (tree / "completed.jsonl").read_text().splitlines():
            result = json.loads(line)["result"]
            uid = result["item_id"]
            task = assignments[uid]["payload"]
            key = (task["suite_id"], int(task["task"].removeprefix("task-")), task["episode"])
            end = result["metadata"]["robosched_clock"]["end"]
            rec, = result["records"]
            require(key in owner and key not in records and begin <= end <= last + 0.0001,
                    "Invalid request completion")
            records[key] = dict(item_id=uid, success=rec["success"], steps=rec["steps"],
                                queries=queries[uid], elapsed_s=round(end-first, 6))
    require(records.keys() == owner.keys(), "Missing request results")
    grouped = {}
    for job in plan:
        values = [records[tuple(key)] for key in job["selection"]]
        grouped[job["name"]] = dict(episodes=len(values), successes=sum(v["success"] for v in values),
                                   last_result_s=max(v["elapsed_s"] for v in values), records=values)
    return basis, paths, dict(jobs=grouped, launches=units)


def compare_blocks(requests, references, candidate):
    """Compare launches inside a common session or in separate programs."""
    cfg, refs, first = collect(requests, references, False)
    test, trees, other = collect(requests, [candidate], True)
    require(cfg == test, "Execution settings differ beyond packing")
    outcome = audit_partitions(refs, trees[0])
    require(outcome["trajectory_verified"], "Different policy input, reply, trajectory or protocol")
    names = first["jobs"]
    for name in names:
        def identity(report):
            return [{k: v for k, v in r.items() if k != "elapsed_s"}
                    for r in report["jobs"][name]["records"]]

        require(identity(first) == identity(other), f"Logical job {name} changed")
    serial = sum(x["seconds"] for x in first["launches"])
    packed = other["launches"][0]["seconds"]
    return dict(matched=outcome["trajectory_pairs"], separate=first, packed=other,
                launch_speedup=serial/packed,
                last_result_s={n: [names[n]["last_result_s"], other["jobs"][n]["last_result_s"]]
                               for n in names})


def compare(reference, candidate):
    requests = json.loads((reference / "requests.json").read_text())
    require(requests == json.loads((candidate / "requests.json").read_text()), "Different requests")
    separate, packed = plans(requests)
    a, r = sequence.inspect(reference)
    b, c = sequence.inspect(candidate)
    require(a == separate and b == packed and not r["restart"] and not c["restart"]
            and r["loads"] == c["loads"], "Expected the same resident policy layout")
    report = compare_blocks(requests, [reference / x["name"] for x in a], candidate / b[0]["name"])
    for path, mode in ((reference, "separate"), (candidate, "packed")):
        require(json.loads((path / "results.json").read_text()) == report[mode], "Result report drift")
    return dict(report, program_seconds=[r["seconds"], c["seconds"]],
                program_speedup=r["seconds"]/c["seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--compare", nargs=2, type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    if opts.compare:
        if opts.args or opts.plan or opts.out or opts.separate:
            parser.error("Use --compare REFERENCE PACKED without run options")
        print(json.dumps(compare(*opts.compare), indent=2, allow_nan=False))
        return
    if not opts.plan or not opts.out or opts.args[:1] != ["--"]:
        parser.error("Use --plan jobs.json --out DIR [--separate] -- <bench options>")
    requests = json.loads(opts.plan.read_text())
    jobs = plans(requests)[0 if opts.separate else 1]
    sequence.run(opts.out, jobs, opts.args[1:], restart=False)
    (opts.out / "requests.json").write_text(json.dumps(requests, indent=2))
    report = collect(requests, [opts.out / j["name"] for j in jobs], not opts.separate)[2]
    (opts.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    for name, row in report["jobs"].items():
        print(f"{name} {row['successes']}/{row['episodes']} last result at {row['last_result_s']:.3f}s")


if __name__ == "__main__":
    main()

