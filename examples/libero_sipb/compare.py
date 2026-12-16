"""Check two complete bench.py runs before reporting a scheduling speedup."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import struct
from pathlib import Path

from robosched.backends.command import parse_task_list
from robosched.cli.pairs import audit_pairs, audit_partitions, validate_exchange


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def selected_items(rows, limits, checkpoint):
    """Rebuild a sparse evaluation independently of the producer's expansion."""
    require(type(rows) is list and rows, "Missing explicit episodes")
    expected = set()
    for row in rows:
        require(type(row) is list and len(row) == 3, "Invalid explicit episode")
        suite, task, ep = row
        require(type(suite) is str and suite in limits and type(task) is int and 0 <= task <= 9
                and type(ep) is int and 0 <= ep <= 49, "Invalid explicit episode index")
        expected.add((checkpoint, f"task-{task:04d}", ep, suite))
    require(len(rows) == len(expected), "Duplicate explicit episode")
    return expected


def check_items(manifest, args, protocol):
    """Two equally incomplete runs can agree. Recreate the requested work."""
    start = args.get("episode_start", 0)
    checkpoints = manifest["checkpoints"]
    require(manifest["suite"] == protocol["suite"]
            and start == protocol.get("episode_start", 0)
            and args["seed"] == protocol["seed"]
            and len(set(checkpoints)) == len(checkpoints)
            and [manifest["checkpoint_paths"][k] for k in checkpoints] == args["checkpoints"],
            "Inconsistent task, checkpoint, seed or episode range")
    mixed = protocol["suite"] == "libero_all"
    partition = args.get("partition")
    if "selection" in args:
        require(mixed and len(checkpoints) == 1 and start == 0 and partition is None
                and args["tasks"] is None and args["episodes"] is None, "Conflicting explicit workloads")
        expected = selected_items(args["selection"], protocol["max_steps"], checkpoints[0])
    else:
        tasks = parse_task_list(args["tasks"])
        require(len(tasks) == len(set(tasks)) and 0 <= start < start + args["episodes"] <= 50,
                "Invalid task or episode range")
        suites = ([partition] if partition else list(protocol["max_steps"])) if mixed else [None]
        expected = {(ck, task, ep, suite) for ck in checkpoints for task in tasks
                    for ep in range(start, start + args["episodes"]) for suite in suites}
    items = manifest["items"]
    require(len(items) == len(expected) == manifest["total_records"], "Incorrect manifest size")
    for item in items:
        payload = item["payload"]
        suite = item["suite_id"] if mixed else None
        key = item["checkpoint_id"], payload["task"], payload["episode"], suite
        if mixed:
            require(suite == payload["suite_id"]
                    and item["max_steps"] == payload["max_steps"] == protocol["max_steps"][suite],
                    "Wrong suite or horizon in mixed workload")
        require(key in expected and item["expected_results"] == 1
                and item["group_id"] == (f"{suite}/{key[1]}" if mixed else key[1])
                and item["env_seed"] == payload["seed"] == key[2],
                "Missing, repeated or mis-seeded episode")
        expected.remove(key)


def check_batches(server, width):
    """Check chronological service spans and the histogram, including partial traces."""
    histogram = {int(b): n for b, n in server["batch_histogram"].items()}
    require(all(1 <= b <= width and type(n) is int and n > 0 for b, n in histogram.items())
            and sum(histogram.values()) == server["batches"]
            and sum(b*n for b, n in histogram.items()) == server["requests"],
            "Inconsistent service histogram")
    if "batch_timing" not in server:
        return
    # Long-running services keep only the latest 20,000 batches.
    trace = server["batch_timing"]
    require(len(trace) == min(server["batches"], 20_000), "Truncated batch trace")
    prev = 0.0
    for arrival, opened, begin, finish, b in trace:
        require(0 <= arrival <= opened <= begin <= finish and prev <= opened
                and math.isfinite(finish) and type(b) is int and histogram.get(b, 0) > 0,
                "Invalid or overlapping batch trace")
        histogram[b] -= 1
        prev = finish


def check_identity(manifest, entries):
    """Earlier persistent workers only echoed the namespaced group.

    Use the validated manifest item, never the task number, ordinal or a
    substring of the filename, to select each episode's simulation limit.
    """
    specs = {item["item_id"]: item for item in manifest["items"]}
    seen = set()
    for entry in entries:
        iid = entry["item_id"]
        require(iid in specs and iid not in seen, "Unknown or repeated episode")
        seen.add(iid)
        row, spec = entry["result"], specs[iid]
        require(all(row.get(k) == spec[k] for k in ("item_id", "group_id", "checkpoint_id"))
                and row.get("suite_id", spec["suite_id"]) == spec["suite_id"],
                "Completion differs from the episode lease")
    require(seen == specs.keys(), "Missing episode")
    return specs


def decode_commands(text, count, expected):
    """Decode only complete, finite, digest-bound seven-axis controls."""
    require(type(text) is str and type(count) is int and 1 <= count <= 520
            and len(text) == 4 * ((28 * count + 2) // 3), "Wrong action payload size")
    raw = base64.b64decode(text, validate=True)
    require(len(raw) == 28 * count and base64.b64encode(raw).decode("ascii") == text
            and hashlib.sha256(raw).hexdigest() == expected
            and all(math.isfinite(x) for (x,) in struct.iter_unpack("<f", raw)),
            "Corrupt or nonfinite recorded controls")
    return raw


def check_actions(args, proto, rows):
    enabled = args.get("record_actions", False)
    require(type(enabled) is bool and proto.get("action_record") ==
            ("float32-le-libero-v1" if enabled else None), "Inconsistent action recording mode")
    for row in rows:
        meta = row["metadata"]
        require(("robosched_commands_v1" in meta) == enabled, "Incorrect command recording coverage")
        if enabled:
            rec = row["records"][0]
            digest = meta["robosched_trajectory_v1"][rec["record_id"]]["actions"]
            decode_commands(meta["robosched_commands_v1"], rec["steps"], digest)


def check_returns(proto, rows):
    """The final action chunk has no next request. Exclude it from the return curve."""
    if "return_clock" not in proto and not any(
            "return_us" in x["metadata"]["robosched_service"] for x in rows):
        return
    require(proto.get("return_clock") == "reply-to-request-us-v1", "Unexpected return timing protocol")
    for row in rows:
        meta = row["metadata"]
        span = meta["robosched_clock"]
        stats = meta["robosched_service"]
        gaps = stats.get("return_us")
        require(type(gaps) is list and len(gaps) == stats["gap_count"] == stats["queries"]-1
                and all(type(g) is int and g >= 0 for g in gaps)
                and sum(gaps) * 1e-6 + meta["inference_wait_s"]
                <= span["end"] - span["request"] + (1+len(gaps))*1e-6,
                "Incomplete or impossible return intervals")


def check_layout(args, engine, srv):
    layout = args.get("input_layout", "original")
    require(layout in ("original", "dense", "direct", "isolated"), "Unrecognized CPU input layout")
    dense = layout != "original"
    direct = layout in ("direct", "isolated")
    hashed = args.get("audit_model_inputs", False)
    readers = args.get("tensor_readers", 1)
    measured = engine.get("model_readers", 1)
    require(type(readers) is int and 1 <= readers <= min(args.get("batch", 32), 32)
            and type(measured) is int and readers == measured
            and (hashed or readers == 1), "Inconsistent tensor reader count")
    require(type(hashed) is bool and (not (dense or hashed) or args["adapter"] == "native"),
            "Invalid CPU input audit settings")
    n = srv["requests"]
    if layout == "isolated":
        helper = engine.get("processor_child", {})
        require(helper.get("calls") == srv["batches"] and
                helper.get("widths") == sorted(map(int, srv["batch_histogram"])) and
                all(type(helper.get(k)) is int and helper[k] > 0 for k in ("sent", "received")) and
                all(type(helper.get(k)) in (float, int) and math.isfinite(helper[k]) and helper[k] > 0
                    for k in ("cpu_s", "elapsed_s")), "Incomplete isolated processor evidence")
    else:
        require("processor_child" not in engine, "Unexpected CPU input process")
    require(engine.get("direct_images", 0) == (2*n if direct else 0),
            "Incorrect direct packing counts")
    if direct:
        token = engine.get("pixel_binary_sha256")
        sizes = engine.get("checked_pixel_shapes")
        require(hashed and type(token) is str and len(token) == 64
                and all(x in "0123456789abcdef" for x in token) and token != hashlib.sha256(b"").hexdigest()
                and type(sizes) is int and sizes == len(srv["batch_histogram"]) > 0,
                "Missing image packing checks")
    else:
        require("pixel_binary_sha256" not in engine and "checked_pixel_shapes" not in engine,
                "Unexpected direct packing metadata")
    require(engine.get("packed_batches", 0) == (srv["batches"] if dense else 0)
            and engine.get("packed_images", 0) == (2*n if dense else 0)
            and engine.get("interleaved_views", 0) in (0, 2*n if dense else 0)
            and engine.get("model_rows", 0) == (n if hashed else 0), "Incorrect CPU input coverage")
    seconds = engine.get("model_hash_s", 0.0)
    require(math.isfinite(seconds) and seconds >= 0 and (seconds > 0) == bool(hashed and n),
            "Unexpected CPU tensor audit timing")


def check_stages(args, srv):
    """Preparation may start during the preceding call, never two calls ahead."""
    mode = args.get("input_stage", "serial")
    if mode == "serial":
        require("input_stages" not in srv, "Unexpected input overlap")
        return
    require(mode == "ahead" and not srv["reloads"] and not srv["canonical_batch"]
            and args["adapter"] != "pi05" and len(args["checkpoints"]) == 1
            and not args.get("sim_slots"), "Invalid input pipeline")
    stats = srv.get("input_stages")
    require(isinstance(stats, dict) and stats["calls"] == srv["batches"]
            and type(stats["reserved"]) is int and 0 <= stats["reserved"] <= max(0, stats["calls"]-1),
            "Missing or invalid input counters")
    frames = stats["timing"]
    require(isinstance(frames, list) and len(frames) == len(srv["batch_timing"]),
            "Incomplete input trace")
    whole = len(frames) == stats["calls"]
    prep = execution = overlap = 0.
    reserved = 0
    previous = None
    for (arrival, opened, begin, finish, size), frame in zip(srv["batch_timing"], frames):
        start, ready, active, end, pending = frame
        require(type(pending) is bool and arrival <= start <= ready <= active <= end <= finish
                and begin <= active and (pending or begin <= start), "Invalid pipeline intervals")
        if pending:
            require(size == args["batch"] and (previous is not None or not whole)
                    and (previous is None or start >= previous[0]), "Invalid batch reservation")
            if previous:
                overlap += max(0., min(ready, previous[1])-start)
        prep += ready-start
        execution += end-active
        reserved += int(pending)
        previous = active, end
    require(reserved == stats["reserved"] if whole else reserved <= stats["reserved"],
            "Reservation count mismatch")
    for k, total in (("prep_s", prep), ("execute_s", execution), ("overlap_s", overlap)):
        value = stats[k]
        delta = 1.1e-6 * len(frames)
        require(math.isfinite(value) and value >= 0 and value >= total-delta
                and (not whole or value <= total+delta), "Input stage timing mismatch")
    require(stats["overlap_s"] <= min(stats["prep_s"], stats["execute_s"]),
            "Overlap exceeds work")


def check_threads(args, proto, rows):
    """Older runs have no worker-side LP_NUM_THREADS attestation."""
    if "return_clock" in proto or any("robosched_lp_threads" in r["metadata"] for r in rows):
        count = args.get("lp_threads")
        require(type(count) is int and count >= 0 and all(
            type(r["metadata"].get("robosched_lp_threads")) is int
            and r["metadata"]["robosched_lp_threads"] == count for r in rows),
            "Worker thread settings differ from plan")
    if ("worker_nice" in args or "base_nice" in args
            or any("robosched_worker_cpu" in r["metadata"] for r in rows)):
        base, step = args.get("base_nice"), args.get("worker_nice")
        require(type(base) is int and type(step) is int and -20 <= base <= 19
                and 0 <= step <= 19 and base + step <= 19, "Invalid worker CPU priority")
        for row in rows:
            obs = row["metadata"].get("robosched_worker_cpu")
            require(isinstance(obs, dict) and type(obs.get("nice")) is int
                    and obs["nice"] == base + step and type(obs.get("cpu_ns")) is int
                    and obs["cpu_ns"] > 0, "Unexpected simulator priority or CPU time")


def check_batch_cpu(args, server):
    if "worker_nice" not in args and "batch_cpu" not in server:
        return
    cpu, n = server.get("batch_cpu"), server["batches"]
    require(isinstance(cpu, dict) and cpu.get("calls") == n
            and type(cpu.get("cpu_ns")) is int and (cpu["cpu_ns"] > 0 if n else cpu["cpu_ns"] == 0)
            and cpu.get("nice") == (args.get("base_nice") if n else None)
            and all(type(cpu.get(k)) is int and cpu[k] >= 0 for k in ("voluntary", "involuntary")),
            "Unexpected batch thread priority, switch counts or CPU time")
    trace = server["batch_timing"]
    if len(trace) == n:
        require(cpu["cpu_ns"] * 1e-9 <= sum(r[3]-r[2] for r in trace)+2e-6*n+0.001,
                "Batch thread CPU exceeds measured service spans")


def check_control(mode, metrics, steps):
    fields = ("jacobian_updates", "gripper_updates")
    if mode == "stock":
        require(not any(k in metrics for k in fields), "Unexpected shared control reads")
        return
    expected = 25 * steps
    require(mode == "fused" and steps > 0 and all(type(metrics.get(k)) is int for k in fields)
            and metrics["gripper_updates"] == expected
            and expected - 1 <= metrics["jacobian_updates"] <= expected,
            "Panda substep counts disagree with the recorded episode")


def check_mesh_passes(args, rows):
    """Tie every episode, including fallback frames, to one requested renderer."""
    library = args.get("pass_library")
    digest = args.get("pass_sha256")
    sampled = args.get("mesh_passes") == "sampled"
    separate = sampled or args.get("mesh_passes", "combined") == "separate"
    if separate:
        require(args["cull_meshes"] and args["renderer"] == "osmesa"
                and type(library) is str and Path(library).is_absolute()
                and type(digest) is str and len(digest) == 64
                and all(c in "0123456789abcdef" for c in digest)
                and digest != hashlib.sha256(b"").hexdigest(), "Invalid per-pass renderer")
    else:
        require(args.get("mesh_passes", "combined") == "combined"
                and library is None and digest is None, "Unexpected renderer binary")
    for row in rows:
        m = row["records"][0]["metrics"]
        require(row["metadata"].get("robosched_pass_sha256") == digest
                and ("split_views" in m) == ("pass_skipped_faces" in m) == separate,
                "Missing or unexpected renderer evidence")
        if separate:
            fields = ("sample_views", "tested_faces", "submitted_faces")
            require(all((k in m) == sampled for k in fields), "Unexpected sampled rendering")
            require(all(type(m[k]) is int for k in ("split_views", "pass_skipped_faces"))
                    and 0 <= m["split_views"] <= m["bounded_views"]
                    and 0 <= m["pass_skipped_faces"] <= m["bounded_faces"] - m["skipped_faces"]
                    and bool(m["pass_skipped_faces"]) == bool(m["split_views"]),
                    "Invalid per-pass mesh counts")
            if sampled:
                require(all(type(m[k]) is int for k in fields)
                        and m["split_views"] <= m["sample_views"] <= m["bounded_views"]
                        and 0 <= m["submitted_faces"] <= m["tested_faces"]
                        and bool(m["sample_views"]) == bool(m["tested_faces"]),
                        "Invalid triangle counts")
        else:
            require(not any(k in m for k in ("sample_views", "tested_faces", "submitted_faces")),
                    "Unexpected sampled geometry")


def check_simulation_window(args, srv, metrics):
    window = srv.get("simulation_window")
    n = args.get("sim_slots", 0)
    order = args.get("sim_order", "fcfs")
    if not n:
        require(window is None and order == "fcfs" and not any("sim_wait_s" in m for m in metrics),
                "Unexpected simulation window")
        return
    require(args["replicas"] == 1 and 1 <= n <= args["workers"]
            and order in ("fcfs", "caas", "tail") and window and window["slots"] == n
            and window["order"] == order and 1 <= window["grant_peak"] <= n,
            "Simulation grant settings mismatch")
    require(window["grants"] == srv["requests"] == sum(m["queries"] for m in metrics)
            and window["ended"] == len(metrics)
            and all(window[k] == 0 for k in ("active", "pending", "running", "abandoned"))
            and 0 <= window["queued"] <= window["grants"]
            and 0 <= window["reordered"] <= window["decisions"] <= window["grants"]
            and (order != "fcfs" or not window["reordered"]), "Incomplete simulation grants")
    require(0 <= window["max_wait_s"] <= window["wait_s"] and window["simulated_s"] > 0
            and all(0 <= m["sim_wait_s"] <= m["policy_s"] + 0.0001 for m in metrics)
            and math.isclose(sum(m["sim_wait_s"] for m in metrics), window["wait_s"],
                             abs_tol=1e-8 * len(metrics)), "Simulation wait accounting disagrees")


def check_routing(args, rows, lanes, reservations):
    """Charge every executed query to one replica, independently of launch order."""
    from robosched.serving.routing import policy_devices

    devices = policy_devices(args["policy_devices"], args["gpu"], args["replicas"])
    dynamic = args["routing"] == "finish"
    require(args["routing"] in ("fixed", "finish") and (reservations is not None) == dynamic
            and len(lanes) == len(devices)
            and (not dynamic or len(devices) == len(reservations) >= 2), "Inconsistent replica group")
    totals = [0] * len(lanes)
    for row in rows:
        proof = row["metadata"]["robosched_routes_v1"]
        uses = proof["requests"]
        n = row["records"][0]["metrics"]["queries"]
        wid, changes = row["worker_id"], proof["changes"]
        require(type(wid) is int and 0 <= wid < args["workers"]
                and len(uses) == len(lanes) and all(type(c) is int and c >= 0 for c in uses)
                and sum(uses) == n and type(changes) is int
                and sum(bool(c) for c in uses) - 1 <= changes <= min(n-1, 2*(n-max(uses)))
                and (dynamic or uses[wid % len(lanes)] == n), "Invalid replica route")
        totals = [a+b for a, b in zip(totals, uses)]
    for i, lane in enumerate(lanes):
        engine = lane["engine"]
        server = lane["server"]
        require(lane["device"] == str(devices[i])
                and totals[i] == engine["real_queries"] == server["requests"]
                and engine["calls"] == server["batches"]
                and engine["canonical_b"] == args["batch"]
                and engine["canonical_l"] == args["length"]
                and engine["real_b_hist"] == server["batch_histogram"]
                and engine["padded_slots"] + totals[i] == args["batch"] * engine["calls"]
                and not server["active_clients"], "Wrong replica device, calls or shape")
        if dynamic:
            book = reservations[i]
            require(book["requests"] == totals[i] and book["last_batch"] == engine["calls"]
                    and math.isfinite(book["estimate_s"]) and book["estimate_s"] >= 0
                    and (book["estimate_s"] > 0) == bool(totals[i]), "Replica reservations disagree")


def check_runtime(cfg, rows, lanes):
    """Validate the measured software stack as well as the requested image protocol."""
    versions = cfg["protocol"]["simulator_versions"]
    observed = rows[0]["metadata"]["robosched_runtime"]
    require(all(row["metadata"]["robosched_runtime"] == observed for row in rows)
            and all(observed[name] and observed[name] == versions[name] for name in ("mujoco", "numpy"))
            and (cfg["args"].get("render_batch")
                 or all(observed.get(k) for k in ("GL_RENDERER", "GL_VENDOR", "GL_VERSION"))),
            "Unexpected simulator installation or renderer")
    runtime, uuids = [], []
    for lane in lanes:
        info = lane["runtime"].copy()
        uuids.append(info.pop("uuid", None))
        require(info.get("python") and info.get("devices", 1) == 1, "Unexpected policy runtime")
        runtime.append(info)
    require(all(entry == runtime[0] for entry in runtime), "Heterogeneous policy runtime")
    if any(uuids):
        ids = [lane["device"] for lane in lanes]
        require(all(uuids) and len(set(uuids)) == len(set(ids)) == len(set(zip(uuids, ids))),
                "Replica and physical device assignments disagree")
    cfg["runtime"] = dict(simulation=observed, policy=runtime[0], device_uuid=uuids)


def check_resident(cfg, pool, rows):
    """Cross-check full-process identities, receipt indices and completion metadata."""
    if "resident" not in cfg:
        require("resident" not in pool and all("robosched_resident" not in r["metadata"] for r in rows),
                "Unrecorded simulator reuse")
        return
    index = cfg["resident"]
    args = cfg["args"]
    n = args["workers"]
    require(type(index) is int and index >= 0 and pool.get("resident") == index and
            args["fingerprint_assets"] and args["preload"] in ("layouts", "imports")
            and not args["fresh_reset"] and not args["share_models"],
            "Unexpected resident simulator settings")
    ids = pool["pids"]
    require(len(ids) == len(set(ids)) == len(pool["workers"]) == n
            and all(type(pid) is int and pid > 0 for pid in ids), "Invalid simulator PIDs")
    for i, receipt in enumerate(pool["workers"]):
        require((receipt["worker"], receipt["job"], receipt["pid"]) == (i, index, ids[i])
                and math.isfinite(receipt["cpu_s"]) and receipt["cpu_s"] >= 0,
                "Invalid simulator receipt")
    require(0 <= pool["warm_workers"] <= n and (index or not pool["warm_workers"])
            and math.isclose(sum(r["cpu_s"] for r in pool["workers"]) + pool["parent_cpu_s"],
                             pool["cpu_s"]) and pool["cpu_s"] > 0, "Invalid pool accounting")
    for row in rows:
        i = row["worker_id"]
        require(type(i) is int and 0 <= i < n and
                row["metadata"].get("robosched_resident") == {"pid": ids[i], "job": index},
                "Receipt does not match the episode worker")


def verify_placement(cfg):
    """Reconstruct each mask before checking the per-process receipts."""
    args, cpus = cfg["args"], cfg["cpus"]
    limit, leave = args["policy_cpus"], args.get("reserve_cpus", 0)
    require(isinstance(cpus, list) and all(type(i) is int and i >= 0 for i in cpus)
            and cpus == sorted(set(cpus))
            and all(type(n) is int and 0 <= n < len(cpus) for n in (limit, leave))
            and not (limit and leave), "Invalid CPU allocation")
    cut = limit + leave
    require(cfg["placement"] == dict(sim=cpus[:-cut] if cut else cpus,
                                     policy=cpus[-limit:] if limit else cpus),
            "Invalid CPU placement")


def read_run(path):
    def load(name):
        return json.loads((path / name).read_text())

    cfg = load("settings.json")
    timing = load("timing.json")
    stats = load("stats.json")
    args = cfg["args"]
    if "reserve_cpus" in args:
        require("policy_cpus" in args, "Incomplete CPU placement")
    if "policy_cpus" in args:
        verify_placement(cfg)
    rule = args.pop("scheduler")
    args.pop("out")
    cfg["startup_width"] = timing["startup_width"]
    wall = float(path.with_name(path.name + ".wall").read_text().split()[0])
    require(math.isfinite(wall) and wall > 0, "Missing outer wall time")
    require(wall + 0.02 >= timing["total_s"], "Outer timer ended too early")
    suite = cfg["protocol"]["suite"]
    require(suite == args.get("suite", "libero_goal"), "Suite mismatch")
    d = path / f"eval/continuous__{suite}"
    summary = json.loads((d / "summary.json").read_text())
    expected = "central_fifo" if rule == "fifo" else "worker_affinity"
    require(summary["policy"] == expected, "Scheduling policy mismatch")
    manifest = json.loads((d / "manifest.json").read_text())
    digest = manifest.pop("sha256")
    check_items(manifest, args, cfg["protocol"])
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
        and summary["integrity"]["coverage_verified"]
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
    entries = [json.loads(x) for x in (d / "completed.jsonl").read_text().splitlines()]
    specs = check_identity(manifest, entries)
    rows = [entry["result"] for entry in entries]
    if ("fingerprint_assets" in args or "assets_sha256" in cfg["protocol"]
            or any("robosched_bench_protocol" in row["metadata"] for row in rows)):
        require(type(args.get("fingerprint_assets")) is bool and type(args.get("asset")) is list,
                "Missing asset configuration")
        verify_assets = args["fingerprint_assets"]
        require(verify_assets == ("assets_sha256" in cfg["protocol"]) == (path/"assets.json").is_file()
                and (verify_assets or not args["asset"]), "Missing or unexpected asset manifest")
        bench_hash = hashlib.sha256(json.dumps(cfg["protocol"], sort_keys=True).encode()).hexdigest()
        require(all(row["metadata"].get("robosched_bench_protocol") == bench_hash for row in rows),
                "Worker protocol hash does not match settings")
        require(0 <= timing["asset_check_s"] <= wall + 0.02
                and (timing["asset_check_s"] > 0) == verify_assets, "Asset timing does not match settings")
        if verify_assets:
            from robosched.core.assets import check_manifest, roots

            check_manifest((path/"assets.json").read_bytes(), cfg["protocol"]["assets_sha256"],
                           roots(args["checkpoints"], args["asset"]))
    if "policy_cpus" in args:
        require(all(row["metadata"]["robosched_cpus"] == cfg["placement"]["sim"] for row in rows),
                "Simulator worker escaped CPU placement")
    check_threads(args, cfg["protocol"], rows)
    require(all(len(row["records"]) == 1 for row in rows), "Expected one record per lease")
    check_actions(args, cfg["protocol"], rows)
    check_mesh_passes(args, rows)
    for row in rows:
        rec = row["records"][0]
        check_control(args.get("controller", "stock"), rec["metrics"], rec["steps"] + cfg["protocol"].get("settle", 0))
    metrics = [row["records"][0]["metrics"] for row in rows]
    if args.get("fresh_reset") and cfg["protocol"].get("reset_target") == "libero-fresh-instance-hard-reset-v2":
        require(all(m["env_created"] == 1 for m in metrics), "Fresh instance reused across episodes")
    if args.get("cull_meshes"):
        require(all(0 <= m["skipped_faces"] <= m["bounded_faces"]
                    and 0 <= m["bounded_views"] <= m["camera_frames"] for m in metrics),
                "Mesh counters exceed the eligible geometry or camera budget")
    pool = {}
    if args.get("preload", "off") != "off":
        pool = load("pool.json")
        expected_scenes = int(args["preload"] == "scene")
        if args["preload"] == "layouts":
            group = args.get("partition") or suite
            if "resident" in cfg and suite == "libero_all":
                catalogs = set(cfg["protocol"]["max_steps"])
            elif "selection" in args:
                catalogs = {s for s, _, _ in args["selection"]}
            else:
                catalogs = set(cfg["protocol"]["max_steps"]) if group == "libero_all" else {group}
            expected_scenes = min(args["cache"], len(catalogs & {"libero_goal", "libero_spatial"}))
            if cfg.get("resident", 0):
                expected_scenes = 0
            ids = pool["catalog_indices"]
            require(len(ids) == len(set(ids)) == expected_scenes and
                    all(type(i) is int and 0 <= i < 10 * len(catalogs)
                        for i in ids), "Unexpected dormant templates")
        require(pool["mode"] == args["preload"] and not pool["failed"]
                and pool["children"] == args["workers"]
                and pool["scenes"] == expected_scenes,
                "Simulator preload accounting mismatch")
    check_resident(cfg, pool, rows)
    if args.get("render_batch"):
        render = load("render.json")
        rt, rs = render["engine"], render["server"]
        require(rt["contexts"] >= 1 and rt["views"] == 2 * rt["tables"]
                and rt["tables"] == rs["requests"]
                and sum(m["camera_frames"] for m in metrics) <= rt["views"]
                and 1 <= rt["readbacks"] == rs["batches"] <= rt["tables"]
                and 0 < rs["max_batch_size_seen"] <= args["render_batch"],
                "Render service accounting mismatch")
    queries = {row["item_id"]: m["queries"] for row, m in zip(rows, metrics)}
    proto = cfg["protocol"]
    require(proto["adapter"] == args["adapter"]
            and proto["horizon"] == (5 if args["adapter"] == "pi05" else 8),
            "Policy adapter or action cadence mismatch")
    if args["adapter"] == "pi05":
        require(proto["L"] == args["length"] == 200, "Incorrect pi05 tokenizer length")
    if "state_audit" in proto:
        require(proto["state_audit"] == "mjSTATE_INTEGRATION-v1"
                and all(row["metadata"]["robosched_integration_v1"]["samples"]
                        == 1 + proto["settle"] + row["records"][0]["steps"] for row in rows),
                "Incomplete integration state stream")
    tensor_audit = args.get("audit_model_inputs", False)
    require(proto.get("tensor_audit") == ("canonical-cpu-sha256-v1" if tensor_audit else None)
            and (not tensor_audit or "exchange_audit" in proto), "Incorrect CPU model input protocol")
    if ("exchange_audit" in proto
            or any("robosched_exchange_v1" in row["metadata"] for row in rows)):
        require(proto.get("exchange_audit") == "bidirectional-sha256-v1", "Invalid exchange protocol")
        for row in rows:
            validate_exchange(row["metadata"].get("robosched_exchange_v1"),
                              row["records"][0], row["item_id"])
            require(("model_inputs" in row["metadata"]["robosched_exchange_v1"]) == tensor_audit,
                    "Missing or unexpected model inputs")
    def horizon(row):
        limits = proto["max_steps"]
        return limits[specs[row["item_id"]]["suite_id"]] if proto["suite"] == "libero_all" else limits

    require(all(
        0 < rec["steps"] <= rec["max_steps"] == horizon(row)
        and (rec["success"] or rec["steps"] == rec["max_steps"])
        and rec["metrics"]["queries"] == math.ceil(rec["steps"] / proto["horizon"])
        for row in rows for rec in row["records"]
    ), "Short episode or wrong policy cadence")
    require(
        len(rows)
        == len(queries)
        == manifest["total_records"]
        == summary["total_episodes"]
        and sum(row["records"][0]["steps"] for row in rows)
        == timing["steps"]
        == summary["total_steps"]
        and sum(row["records"][0]["success"] for row in rows)
        == timing["successes"]
        == summary["successes"],
        "Episode counts disagree",
    )
    eng = stats["engine"]
    valid = sum(queries.values())
    capacity = eng["calls"] * args["batch"]
    require(
        valid == eng["real_queries"] == timing["queries"]
        and valid + eng["padded_slots"] == capacity
        and capacity > 0,
        "Batch counters disagree",
    )
    service = [row["metadata"]["robosched_service"] for row in rows]
    check_returns(proto, rows)
    if "pipeline" in args:
        # Each batch contributes exactly one unit, spread over real requests.
        require(
            all(
                s["width"] == args["batch"] and s["queries"] == m["queries"]
                for s, m in zip(service, metrics)
            )
            and math.isclose(
                sum(s["batch_equivalents"] for s in service),
                eng["calls"],
                abs_tol=1e-7,
            ),
            "Worker and server batch accounting disagree",
        )
        if rule == "occupancy" or any("gap_count" in s for s in service):
            require(all(s["gap_count"] == s["queries"] - 1
                        and type(s["missed_starts"]) is int and 0 <= s["missed_starts"] <= 64 * s["gap_count"]
                        for s in service), "Invalid return timing accounting")
    lanes = stats.get("replicas", [stats])
    require(len(lanes) == args.get("replicas", 1), "Replica count mismatch")
    if ("routing" in args or (path / "routes.json").exists()
            or any("robosched_routes_v1" in row["metadata"] for row in rows)):
        book = load("routes.json") if (path / "routes.json").exists() else None
        check_routing(args, rows, lanes, book)
    if "simulator_versions" in cfg["protocol"]:
        check_runtime(cfg, rows, lanes)
    require(sum(r["server"]["requests"] for r in lanes) == valid
            and sum(r["server"]["batches"] for r in lanes) == eng["calls"],
            "Replica totals disagree")
    for lane in lanes:
        srv = lane["server"]
        if "policy_cpus" in args:
            require(lane["cpus"] == cfg["placement"]["policy"], "Policy CPU placement mismatch")
            require(type(args.get("tensor_readers", 1)) is int
                    and args.get("tensor_readers", 1) <= len(lane["cpus"]),
                    "Tensor readers exceed the service CPU mask")
        check_batches(srv, args["batch"])
        check_batch_cpu(args, srv)
        check_layout(args, lane["engine"], srv)
        check_stages(args, srv)
        order = args.get("batch_order", "fifo")
        if order == "fifo":
            require("request_order" not in srv, "Unexpected request ordering")
        else:
            from robosched.serving.remaining import audit_order

            expected = {row["item_id"]: (row["group_id"], math.ceil(horizon(row) / proto["horizon"]),
                                          queries[row["item_id"]]) for row in rows}
            require(len(lanes) == 1 and srv["request_order"]["order"] == order
                    and srv["request_order"].get("workers", 0) == (args["workers"] if order == "slots" else 0)
                    and audit_order(srv["request_order"], expected)["decisions"] == valid,
                    "Inconsistent service priority trace")
        check_simulation_window(args, srv, metrics)
        require(
            srv["current_checkpoint"] == args["checkpoints"][-1], "Wrong checkpoint"
        )
        require(
            srv.get("adaptive_wait", False) == args.get("adaptive_wait", False),
            "Batch window mismatch",
        )
        require(srv.get("service_wait", False) == args.get("service_wait", False),
                "Service wait mismatch")
        require(srv.get("cycle_wait_ms", 0) == args.get("cycle_wait_ms", 0),
                "Cycle wait mismatch")
        require(srv.get("period_wait_ms", 0) == args.get("period_wait_ms", 0),
                "Period wait mismatch")
        if args.get("period_wait_ms"):
            modes = [srv[k] for k in ("period_may_wait", "period_continuous", "period_sufficient")]
            require(not args.get("cycle_wait_ms") and all(type(n) is int and n >= 0 for n in modes)
                    and sum(modes) <= srv["batches"], "Inconsistent period counts")
        if args.get("cycle_wait_ms") or args.get("period_wait_ms"):
            require(0 <= srv["cycle_joined"] <= srv["cycle_extended"] <= srv["batches"]
                    and 0 <= srv["cycle_ends"] <= srv["requests"], "Invalid cycle counts")
    if args.get("adaptive_wait"):
        samples = sum(x["server"].get("gap_samples", 0) for x in lanes)
        require(samples > 0 or valid == len(rows), "No within-episode timing samples")
    return (
        cfg,
        d,
        queries,
        {
            "rule": rule,
            "pipeline": args.get("pipeline", "standard"),
            **({"input_stage": args["input_stage"], **{
                "input_" + k: sum(lane["server"].get("input_stages", {}).get(k, 0) for lane in lanes)
                for k in ("reserved", "overlap_s", "prep_s", "execute_s")
            }} if args.get("input_stage") == "ahead" else {}),
            "single_build": (args.get("single_build", False) or args.get("pipeline") == "shared")
                            and not args.get("fresh_reset", False),
            "seconds": wall,
            "eval_s": summary["makespan_s"],
            "outside_eval_s": round(wall - summary["makespan_s"], 4),
            "builds": sum(m["env_created"] for m in metrics) + pool.get("scenes", 0)
                      + (len(rows) if args.get("fresh_reset") else 0),
            "parent_prepare_s": pool.get("prepare_s", 0.0),
            "context_worker_s": round(math.fsum(m.get("context_setup_s", 0) for m in metrics), 4),
            "build_worker_s": round(math.fsum(m["build_s"] for m in metrics), 4),
            "queries": valid,
            "padded_slots": eng["padded_slots"],
            "calls": eng["calls"],
            "fill": round(valid / capacity, 5),
        },
    )


def compare_suites(references, candidate):
    """Compare serial, disjoint suite processes against one mixed process."""
    cfg, right, queries, combined = read_run(candidate)
    require(cfg["protocol"]["suite"] == "libero_all" and cfg["args"].get("partition") is None
            and "selection" not in cfg["args"],
            "Expected a complete cross-suite run")
    parts = []
    times = {}
    seen = {}
    for path in references:
        other, d, q, row = read_run(path)
        name = other["args"].get("partition")
        require(name and name not in times, "Repeated or missing suite partition")
        other["args"]["partition"] = None
        require(cfg == other and row["rule"] == combined["rule"],
                "Use identical devices, scheduling, simulation and policy settings in every partition")
        require(not (q.keys() & seen.keys()), "Duplicate queries across partitions")
        seen.update(q)
        times[name] = row
        parts.append(d)
    require(seen == queries and times.keys() == cfg["protocol"]["max_steps"].keys(),
            "Incomplete suite coverage or query drift")
    audit = audit_partitions(parts, right)
    require(audit["trajectory_verified"], "Partitioned trajectory or protocol mismatch")
    total = sum(row["seconds"] for row in times.values())
    return dict(matched=audit["trajectory_pairs"], partitions=times, candidate=combined,
                separate_s=round(total, 4), speedup=round(total/combined["seconds"], 5),
                time_saved_pct=round(100*(1-combined["seconds"]/total), 2))


def bind_software(path, cfg, source):
    """Use the actual source index content to identify a per-run metadata file."""
    require(type(source) is bytes and json.loads(source).get("format") == "libero-sources-v1",
            "Missing declared software")
    expected = {".": [len(source), hashlib.sha256(source).hexdigest()]}
    assets = json.loads((path/"assets.json").read_bytes())["files"]
    require(assets.get("software") == expected, "Different software fingerprint")
    paths = cfg["args"]["asset"]
    indices = [i for i, item in enumerate(paths) if item.startswith("software=")]
    require(len(indices) == 1, "Expected a single software index")
    paths[indices[0]] = "software=sha256:" + expected["."][1]


def compare(reference: Path, candidate: Path, *, include_pipeline=False, include_simulation=False,
            include_wait=False, include_placement=False, include_workers=False, include_threads=False,
            include_devices=False, include_routing=False, software_index=None):
    a, left, q1, ref = read_run(reference)
    b, right, q2, new = read_run(candidate)
    if software_index is not None:
        bind_software(reference, a, software_index)
        bind_software(candidate, b, software_index)
    if include_workers:
        for cfg, result in ((a, ref), (b, new)):
            result["workers"] = cfg["args"].pop("workers")
    if include_threads:
        for cfg, result in ((a, ref), (b, new)):
            require(cfg["args"]["renderer"] == "osmesa", "Thread comparisons require OSMesa")
            result["lp_threads"] = cfg["args"].pop("lp_threads")
            if "worker_nice" in cfg["args"]:
                result["worker_nice"] = cfg["args"].pop("worker_nice")
    if include_devices:
        from robosched.serving.routing import policy_devices

        for cfg, result in ((a, ref), (b, new)):
            options = cfg["args"]
            result["policy_devices"] = policy_devices(
                options.pop("policy_devices"), options.pop("gpu"), options.pop("replicas")
            )
            result["startup_width"] = cfg.pop("startup_width")
            if "runtime" in cfg:
                result["device_uuid"] = cfg["runtime"].pop("device_uuid")
    if include_routing:
        for cfg, result in ((a, ref), (b, new)):
            result["routing"] = cfg["args"].pop("routing")
    if include_placement:
        for cfg in (a, b):
            cfg["args"].pop("reserve_cpus", None)
            cfg["args"].pop("policy_cpus", None)
            cfg.pop("placement", None)
    if include_pipeline:
        # Only initialization, shutdown and input preparation may differ. Keep
        # workers, devices, evaluation protocol and service settings fixed.
        changed = any(a["args"].get(k, default) != b["args"].get(k, default) for k, default in
                      (("input_layout", "original"), ("tensor_readers", 1)))
        require(not changed or all(z["args"].get("audit_model_inputs") for z in (a,b)),
                "Changing CPU input layout requires --audit-model-inputs on both runs")
        for cfg in (a, b):
            cfg["args"].pop("pipeline", None)
            cfg["args"].pop("single_build", None)
            cfg["args"].pop("input_stage", None)
            cfg["args"].pop("input_layout", None)
            cfg["args"].pop("tensor_readers", None)
    if include_wait:
        for cfg in (a, b):
            for flag in ("service_wait", "adaptive_wait", "wait_ms", "cycle_wait_ms", "period_wait_ms",
                         "sim_order", "sim_slots", "batch_order"):
                cfg["args"].pop(flag, None)
    if include_simulation:
        # The rasterizer and sample count remain part of the strict protocol.
        for cfg, measured in ((a, ref), (b, new)):
            if "resident" in cfg:
                measured["resident_job"] = cfg.pop("resident")
            for flag in ("share_models", "fast_physics", "reuse_layouts", "preload", "cull_meshes", "fresh_reset",
                         "render_batch", "render_wait_ms", "mesh_passes", "pass_library", "pass_sha256",
                         "controller"):
                cfg["args"].pop(flag, None)
    require(a == b, "Unequal resources, startup width or evaluation settings")
    require(q1 == q2, "Per-episode query counts differ")
    audit = audit_pairs(left, right)
    require(audit["trajectory_verified"], "Trajectory or evaluation protocol mismatch")
    return {
        "matched": audit["trajectory_pairs"],
        **({"worker_count_changed": ref["workers"] != new["workers"]} if include_workers else {}),
        **({"render_threads_changed": ref["lp_threads"] != new["lp_threads"]} if include_threads else {}),
        **({"worker_priority_changed": ref["worker_nice"] != new["worker_nice"]}
           if include_threads and "worker_nice" in ref else {}),
        **({"policy_devices_changed": ref["policy_devices"] != new["policy_devices"]} if include_devices else {}),
        "reference": ref,
        "candidate": new,
        "speedup": round(ref["seconds"] / new["seconds"], 5),
        "time_saved_pct": round(100 * (1 - new["seconds"] / ref["seconds"]), 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--include-devices", action="store_true",
                        help="Explicit GPU or replica scaling comparison, retaining the same CPU set")
    parser.add_argument("--include-routing", action="store_true",
                        help="Compare per-worker and per-request replica selection")
    parser.add_argument("--include-threads", action="store_true",
                        help="Allow different LP_NUM_THREADS or worker priority within the same CPU set")
    parser.add_argument("--include-workers", action="store_true",
                        help="Allow different simulator counts on the same CPU set and GPU")
    parser.add_argument("--include-placement", action="store_true",
                        help="Compare how the same logical CPUs are divided between service and simulation")
    parser.add_argument("--other-part", type=Path, action="append",
                        help="Additional disjoint libero_all reference partition (repeat three times)")
    parser.add_argument(
        "--include-wait", action="store_true",
        help="Compare collection or simulation window settings at fixed batch shape and worker count",
    )
    parser.add_argument(
        "--include-simulation",
        action="store_true",
        help="Compare simulation optimizations under the same image and policy protocol",
    )
    parser.add_argument(
        "--include-pipeline",
        action="store_true",
        help="Also compare initialization, shutdown and input preparation optimizations",
    )
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        if args.other_part:
            require(not (args.include_pipeline or args.include_wait or args.include_simulation
                         or args.include_placement or args.include_workers or args.include_devices
                         or args.include_routing or args.include_threads),
                    "Suite fusion requires matching execution settings")
            print(json.dumps(compare_suites([args.reference, *args.other_part], args.candidate), indent=2))
            raise SystemExit(0)
        print(
            json.dumps(
                compare(
                    args.reference,
                    args.candidate,
                    include_pipeline=args.include_pipeline,
                    include_placement=args.include_placement,
                    include_simulation=args.include_simulation,
                    include_wait=args.include_wait,
                    include_workers=args.include_workers,
                    include_threads=args.include_threads,
                    include_devices=args.include_devices,
                    include_routing=args.include_routing,
                ),
                indent=2,
            )
        )
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))
