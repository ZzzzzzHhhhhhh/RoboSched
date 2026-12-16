"""Execute ordered LIBERO jobs with a fixed checkpoint and fresh job state.

Call with --plan PLAN --out DIR [--restart | --keep-sim] -- followed by bench.py options.
The parent owns the model and waits for its shutdown. An external GNU time
measurement named DIR.wall is required for a comparison of entire sequences.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import bench
from compare import compare, read_run, require
from session import PolicyGroup


def validate(rows):
    """Restrict the per-job interface. Policy and device belong to the session."""
    options = {"name", "suite", "partition", "episode_start", "episodes", "tasks", "selection",
               "scheduler", "workers", "preload", "simulation", "wait_ms", "cycle_wait_ms",
               "sim_slots", "sim_order", "period_wait_ms", "routing", "mesh_passes", "lp_threads",
               "input_stage", "input_layout", "controller", "batch_order", "worker_nice", "reserve_cpus",
               "tensor_readers"}
    require(type(rows) is list and rows, "Expected a nonempty list of jobs")
    names = set()
    for row in rows:
        require(type(row) is dict and "name" in row and row.keys() <= options, "Bad job keys")
        name = row["name"]
        require(isinstance(name, str) and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name)
                and name not in names, "Unsafe or repeated job name")
        names.add(name)
        if "selection" in row:
            require(not ({"suite", "partition", "tasks", "episodes", "episode_start"} & row.keys()),
                    "An explicit selection defines all tasks, suites and initial states")
            bench.selection_suites(row["selection"])
        else:
            start = row.get("episode_start", 0)
            count = row.get("episodes")
            require(type(start) is int and type(count) is int and 0 <= start < start + count <= 50,
                    "Bad episode range")
        for key in ("tasks", "partition", "suite", "scheduler", "preload"):
            if key in row:
                require(isinstance(row[key], str) and row[key] and not row[key].startswith("-"),
                        f"Invalid {key}")
        for key in ("wait_ms", "cycle_wait_ms", "period_wait_ms"):
            if key in row:
                v = row[key]
                require(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 5000, f"Invalid {key}")
        if "workers" in row:
            require(type(row["workers"]) is int and row["workers"] > 0, "Invalid worker count")
        if "lp_threads" in row:
            require(type(row["lp_threads"]) is int and row["lp_threads"] >= 0, "Invalid thread count")
        if "worker_nice" in row:
            require(type(row["worker_nice"]) is int and 0 <= row["worker_nice"] <= 19,
                    "Invalid worker nice increment")
        if "reserve_cpus" in row:
            require(type(row["reserve_cpus"]) is int and row["reserve_cpus"] >= 0,
                    "Invalid CPU reservation")
        if "routing" in row:
            require(row["routing"] in ("fixed", "finish"), "Unknown replica routing")
        if "mesh_passes" in row:
            require(row["mesh_passes"] in ("combined", "separate", "sampled"), "Unknown rendering mode")
        if "input_stage" in row:
            require(row["input_stage"] in ("serial", "ahead"), "Unknown input pipeline")
        if "input_layout" in row:
            require(row["input_layout"] in ("original", "dense", "direct", "isolated"), "Unknown CPU input layout")
        if "tensor_readers" in row:
            require(type(row["tensor_readers"]) is int and 1 <= row["tensor_readers"] <= 32,
                    "Invalid tensor reader count")
        if "controller" in row:
            require(row["controller"] in ("stock", "fused"), "Unknown controller mode")
        if "batch_order" in row:
            require(row["batch_order"] in ("fifo", "remaining", "drain", "caps", "slots"),
                    "Unknown request order")
        if "sim_slots" in row:
            require(type(row["sim_slots"]) is int and row["sim_slots"] >= 0, "Invalid slot count")
        if "sim_order" in row:
            require(row["sim_order"] in ("fcfs", "caas", "tail"), "Invalid simulation order")
        if "simulation" in row:
            require(row["simulation"] in bench.SIMULATIONS and "preload" not in row,
                    "Use a simulation profile or an explicit preload mode")
    return rows


@contextmanager
def program(out, common, *, restart=False, keep_sim=False):
    """Yield submit(job) -> Path. The next job may depend on the preceding result.

    Use from one thread. A failed launch invalidates the program. Only a
    successful context exit writes the complete program and outer timer.
    For offline comparisons also capture the process with GNU time.
    """
    require(not (keep_sim and restart), "Retained simulators require one immutable policy session")
    common = tuple(common)
    require(not any(v.split("=")[0] == "--out" for v in common), "Use only the sequence output")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    info = dict(plan=[], restart=restart, jobs=[])
    thread, names, ready = threading.get_ident(), set(), True
    with ExitStack() as stack:
        log = stack.enter_context((out / "service.log").open("a"))
        session = None if restart else stack.enter_context(PolicyGroup(log))
        pool = None
        if keep_sim:
            from resident import ResidentPool

            pool = stack.enter_context(ResidentPool(out))
            info["resident"] = True

        def submit(job):
            nonlocal ready
            require(ready and thread == threading.get_ident(), "Expected one open, idle program")
            validate([job])
            job = json.loads(json.dumps(job, allow_nan=False))
            name = job["name"]
            require(name not in names, "Repeated job name")
            ready = False
            begin = time.monotonic()
            extra = [f"--{k.replace('_', '-')}={v}" for k, v in job.items() if k not in ("name", "selection")]
            argv = [*common, "--out", str(out / name), *extra]
            if restart:
                with PolicyGroup(log) as owner:
                    bench.main(argv, session=owner, selection=job.get("selection"))
            else:
                bench.main(argv, session=session, selection=job.get("selection"), pool=pool)
            elapsed = time.monotonic() - begin
            # One job interval, not an additional independent cold-start sample.
            (out / (name + ".wall")).write_text(f"{elapsed:.9f}\n")
            info["jobs"].append(dict(name=name, elapsed_s=elapsed))
            info["plan"].append(job)
            names.add(name)
            ready = True
            return out / name

        try:
            yield submit
            require(ready and names, "No completed program or failed job")
        finally:
            ready = False
    info["total_s"] = time.monotonic() - started
    (out / "sequence.json").write_text(json.dumps(info, indent=2, allow_nan=False))


def run(out, plan, common, restart, *, keep_sim=False):
    validate(plan)
    with program(out, common, restart=restart, keep_sim=keep_sim) as submit:
        for job in plan:
            submit(job)


def inspect(path):
    info = json.loads((path / "sequence.json").read_text())
    jobs = validate(info["plan"])
    require(type(info["restart"]) is bool and len(info["jobs"]) == len(jobs), "Incomplete program")
    outer = float(path.with_name(path.name + ".wall").read_text().split()[0])
    require(math.isfinite(outer) and outer + 0.02 >= info["total_s"] >= sum(
        row["elapsed_s"] for row in info["jobs"]), "Invalid outer timer")
    pid = signature = None
    pool_ids = None
    retained = info.get("resident", False)
    require(type(retained) is bool and not (retained and info["restart"]), "Invalid session scope")
    loads = 0
    totals = dict(episodes=0, calls=0, queries=0, boot_s=0.0)
    for idx, (job, measured) in enumerate(zip(jobs, info["jobs"])):
        name = job["name"]
        folder = path / name
        require(name == measured["name"], "Wrong job order")
        cfg, _, queries, row = read_run(folder)
        require(("resident" in cfg) == retained, "Simulator lifetime differs from program")
        if retained:
            pool = json.loads((folder / "pool.json").read_text())
            require(cfg["resident"] == idx and (not idx or pool["pids"] == pool_ids),
                    "Simulation processes changed across jobs")
            pool_ids = pool["pids"]
        require(abs(measured["elapsed_s"] - row["seconds"]) < 1e-6, "Incorrect job timing")
        for k, val in job.items():
            if k == "simulation":
                expanded = bench.simulation_settings(val, cfg["args"]["suite"])
                require(all(cfg["args"][key] == v for key, v in expanded.items()),
                        "Simulation switches differ from plan")
            elif k != "name":
                actual = row["rule"] if k == "scheduler" else cfg["args"][k]
                require(val == actual, f"Job differs from plan on {k}")
        stats = json.loads((folder / "stats.json").read_text())
        lanes = stats.get("replicas", [stats])
        first = info["restart"] or idx == 0
        loads += len(lanes) * int(first)
        fields = (cfg["args"]["checkpoints"], cfg["args"]["policy_python"], cfg["args"]["gpu"],
                  cfg["placement"]["policy"], cfg["protocol"]["seed"], cfg["protocol"]["adapter"],
                  cfg["protocol"]["B"], cfg["protocol"]["L"], cfg["protocol"]["code"],
                  cfg["protocol"].get("assets_sha256"), cfg["args"].get("policy_devices"),
                  cfg["args"]["replicas"])
        if signature is None:
            signature = fields
        require(fields == signature and len(lanes) == fields[-1], "Unexpected policy session state")
        pids = tuple(lane["session"]["pid"] for lane in lanes)
        require(len(set(pids)) == len(lanes) and min(pids) > 0 and (first or pid == pids),
                "Unexpected service restart")
        pid = pids
        init = 0.0
        for lane in lanes:
            part = lane["session"]
            require(fields[0] == [part["checkpoint"]] and not lane["server"]["reloads"]
                    and not lane["server"]["active_clients"]
                    and part["index"] == (0 if first else idx), "Incomplete service drain")
            boot = lane["engine"]["boot_s"]
            require((first and boot > 0) or (not first and boot == 0), "Incorrect load accounting")
            init += boot
        totals["episodes"] += len(queries)
        totals["calls"] += row["calls"]
        totals["queries"] += row["queries"]
        totals["boot_s"] += init
    if retained:
        totals["resident_workers"] = len(pool_ids)
    return jobs, dict(restart=info["restart"], seconds=outer, loads=loads, **totals)


def compare_sequences(a, b, *, include_wait=False, include_simulation=False, include_pipeline=False):
    jobs, ref = inspect(a)
    plan, new = inspect(b)
    require([j["name"] for j in jobs] == [j["name"] for j in plan], "Unmatched sequence")
    checks = [compare(a / j["name"], b / j["name"], include_wait=include_wait,
                      include_pipeline=include_pipeline,
                      include_simulation=include_simulation) for j in jobs]
    matched = sum(x["matched"] for x in checks)
    require(ref["episodes"] == matched == new["episodes"] and ref["queries"] == new["queries"],
            "Sequence coverage or query mismatch")
    return dict(reference=ref, candidate=new, matched=matched,
                speedup=ref["seconds"]/new["seconds"], jobs=[j["name"] for j in jobs])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--restart", action="store_true",
                        help="Control arm. Fully reload the same checkpoint for each job")
    parser.add_argument("--keep-sim", action="store_true",
                        help="Keep fixed Linux OSMesa workers and their caches across job barriers")
    parser.add_argument("--compare", type=Path, nargs=2)
    parser.add_argument("--include-wait", action="store_true")
    parser.add_argument("--include-pipeline", action="store_true")
    parser.add_argument("--include-simulation", action="store_true")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare_sequences(*args.compare, include_wait=args.include_wait,
                                           include_pipeline=args.include_pipeline,
                                           include_simulation=args.include_simulation), indent=2))
        return
    if not args.plan or not args.out or args.args[:1] != ["--"]:
        parser.error("Expected --plan PLAN --out DIR -- followed by benchmark flags")
    run(args.out, json.loads(args.plan.read_text()), args.args[1:], args.restart, keep_sim=args.keep_sim)


if __name__ == "__main__":
    main()
