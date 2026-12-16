"""Analysis, comparison tables, episode agreement audit, and ASCII Gantt charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_run_summary(run_dir: Path) -> dict[str, Any]:
    return json.loads((Path(run_dir) / "summary.json").read_text(encoding="utf-8"))


def load_run_records(run_dir: Path) -> dict[str, bool]:
    recs = json.loads((Path(run_dir) / "records.json").read_text(encoding="utf-8"))
    return {str(r["record_id"]): bool(r["success"]) for r in recs}


def format_gantt(run_dir: Path, width: int = 52) -> str:
    s = load_run_summary(run_dir)
    mk = max(1e-6, float(s["makespan_s"]))
    lines = [
        f"[{s['policy']}|{s.get('pilot_mode', 'blocking')}] makespan={mk:.1f}s  "
        f"pilot={s['pilot_s']:.1f}s  tail_idle={s['tail_idle_ratio']*100:.1f}%  "
        f"steals={s['rebalance_steals']}  faults={s.get('fault_recoveries', 0)}"
    ]
    for nid, info in sorted(s["per_node"].items()):
        fin = float(info["finish_s"])
        fill = max(0, min(width, int(round((fin / mk) * width))))
        bar = "#" * fill + "." * (width - fill)
        status_tag = "" if info.get("status", "alive") == "alive" else f" [{info['status'].upper()}]"
        lines.append(
            f"  {nid:<12} (gpu={info['gpu_device']} K={info['concurrency']}) |{bar}| "
            f"{fin:6.1f}s (idle {info['tail_idle_s']:5.1f}s, ep={info['completed_episodes']:2d}, "
            f"in={info['steals_taken']}, out={info['steals_given']}){status_tag}"
        )
    return "\n".join(lines)


def print_analysis(run_dirs: list[Path], baseline_dir: Path | None = None) -> None:
    if not run_dirs:
        return
    base_dir = baseline_dir or run_dirs[0]
    base_summary = load_run_summary(base_dir)
    base_makespan = max(1e-6, float(base_summary["makespan_s"]))
    if any(load_run_summary(d).get("pruned_items") for d in [base_dir,*run_dirs]):
        print("Partial evaluations included. SR covers observed items and timings may reflect different budgets.")

    header = (
        f"{'Run':<30} {'Policy':<22} {'Mode':<8} {'Makespan':>8} {'WallTot':>8} {'Spdup':>6} "
        f"{'Idle':>6} {'Imbal':>7} {'Mid':>3} {'Stl':>3} {'Spc':>3} "
        f"{'Sw':>4} {'RPCms':>6} {'Steps/s':>7} {'SR':>6} {'OK':>3}"
    )
    print(header)
    print("-" * len(header))

    summaries: list[tuple[Path, dict[str, Any]]] = []
    for rdir in run_dirs:
        s = load_run_summary(rdir)
        summaries.append((rdir, s))
        sp = base_makespan / max(1e-6, float(s["makespan_s"]))
        ok = "YES" if s["integrity"]["coverage_verified"] else "NO"
        pm = "warm" if s.get("used_cost_cache") else str(s.get("pilot_mode", "blk"))[:4]
        sm = "A" if s.get("start_mode") == "async" else "B"
        mode = f"{pm}/{sm}"
        wt = float(s.get("wall_total_s", s["makespan_s"]))
        print(
            f"{rdir.name:<30} {s['policy']:<22} {mode:<8} {s['makespan_s']:7.2f}s {wt:7.2f}s "
            f"{sp:5.2f}x {s['tail_idle_ratio']*100:5.1f}% "
            f"{s['load_imbalance_factor']:6.3f}x {s.get('mid_run_rebalance_items', 0):3d} "
            f"{s['rebalance_steals']:3d} {s.get('speculative_wins', 0):3d} "
            f"{s['task_switches_total']:4d} {s['coordinator_rpc']['mean_ms']:6.2f} "
            f"{s['aggregate_steps_per_s']:7.2f} {s['success_rate']*100:5.1f}% {ok:>3}"
        )

    print("\n=== Per-Node Breakdown ===")
    for rdir, s in summaries:
        print(f"\n[{rdir.name}] policy={s['policy']} pilot_mode={s.get('pilot_mode')} makespan={s['makespan_s']}s")
        for nid, info in sorted(s["per_node"].items()):
            print(
                f"  {nid:<12} gpu={info['gpu_device']} K={info['concurrency']} g={info['replicas']} "
                f"status={info.get('status','alive'):<6} ep={info['completed_episodes']:3d} "
                f"steps={info['completed_steps']:6d} finish={info['finish_s']:6.2f}s "
                f"idle={info['tail_idle_s']:6.2f}s rate={info['effective_rate_steps_s']:6.1f} steps/s "
                f"in={info['steals_taken']} out={info['steals_given']} sw={info['task_switches']}"
            )

    print("\n=== Per-Task Cost Distribution (from baseline) ===")
    print(f"{'Task':<14} {'Ep':>4} {'SR':>7} {'MeanSteps':>10} {'Min':>5} {'Max':>5} {'MeanTime':>9} {'MaxTime':>9}")
    for gid, tinfo in sorted(
        base_summary["per_task"].items(), key=lambda kv: -kv[1]["mean_steps"]
    ):
        print(
            f"{gid:<14} {tinfo['episodes']:4d} {tinfo['success_rate']*100:6.1f}% "
            f"{tinfo['mean_steps']:10.1f} {tinfo['min_steps']:5d} {tinfo['max_steps']:5d} "
            f"{tinfo['mean_elapsed_s']:8.2f}s {tinfo['max_elapsed_s']:8.2f}s"
        )


def format_profile(run_dir: Path) -> str:
    """Summarize host timers even if a worker exited without publishing a summary."""
    path = Path(run_dir) / "profile.json"
    if not path.is_file():
        return f"[{path.parent.name}] No profile.json. Run with --profile to collect timings."
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema") != 1:
        raise ValueError(f"Unsupported profile schema in {path}")
    lines = [
        f"[{path.parent.name}] launcher={report['launcher_s']:.4f}s "
        f"coordinator_ready={report['coordinator_ready_s']:.4f}s",
        "Timers include nested and concurrent calls. Do not sum stage totals.",
    ]
    lines.extend(simulator_profile(run_dir))
    lines.extend(affinity_profile(run_dir))
    roles = [("coordinator", report["coordinator"])]
    roles.extend((f"node {nid}", data) for nid, data in sorted(report["nodes"].items()))
    for role, scope in roles:
        if scope is None:
            lines.append(f"  {role}  missing process report")
            continue
        rss = scope.get("peak_rss_bytes")
        peak = f"{rss / 2**20:.1f} MiB" if rss is not None else "unknown"
        lines.append(
            f"  {role}  wall={scope['wall_s']:.4f}s  CPU={scope['cpu_s']:.4f}s  peak RSS={peak}"
        )
        counts = scope["counters"]
        if counts:
            counters = "  ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            if counts.get("slot_capacity"):
                counters += f"  utilization={counts['slot_steps'] / counts['slot_capacity']:.1%}"
            lines.append(f"    {counters}")
        lines.append(
            f"    {'Stage':<27} {'Calls':>9} {'Total s':>10} {'p50 ms':>11} "
            f"{'p95 ms':>11} {'Max ms':>11}"
        )
        for name, row in sorted(scope["stages"].items(), key=lambda kv: -kv[1]["total_s"]):
            lines.append(
                f"    {name:<27} {row['calls']:9d} {row['total_s']:10.5f} "
                f"{row['p50_ms']:11.4f} {row['p95_ms']:11.4f} {row['max_ms']:11.4f}"
            )
    return "\n".join(lines)


def simulator_profile(run_dir: Path) -> list[str]:
    """Aggregate successful item timings on demand, after evaluation has finished."""
    wal = Path(run_dir) / "completed.jsonl"
    if not wal.is_file():
        return []
    items = episodes = builds = hits = misses = 0
    totals = dict.fromkeys(("build_s", "reset_s", "set_init_state_s", "step_s"), 0.0)
    wait = 0.0
    with wal.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                result = json.loads(line)["result"]
            except json.JSONDecodeError:
                if not line.endswith("\n"):  # interrupted last append
                    break
                raise
            meta = result.get("metadata") or {}
            sample = meta.get("robosched_sim")
            if not sample:
                continue
            items += 1
            episodes += len(result.get("records", []))
            builds += int(sample.get("build_s", 0) > 0)
            hits += sample.get("mjcf_hits", 0)
            misses += sample.get("mjcf_misses", 0)
            wait += meta.get("inference_wait_s", 0.0)
            for key in totals:
                totals[key] += sample.get(key, 0.0)
    if not items:
        return []
    lines = [
        (f"  LIBERO profiled items={items} episodes={episodes} builds={builds} "
        f"items_without_build={items - builds}"),
        "    Worker seconds  " + "  ".join(f"{key}={s:.3f}" for key, s in totals.items())
        + f"  policy_wait_s={wait:.3f}",
    ]
    if hits + misses:
        lines.append(f"    MJCF template hits={hits} compiles={misses}")
    return lines


def affinity_profile(run_dir: Path) -> list[str]:
    """Diagnose the adaptive rule without mixing predictions with worker times."""
    from collections import Counter

    path = Path(run_dir) / "timeline.jsonl"
    if not path.is_file():
        return []
    counts = Counter()
    live = active = samples = 0
    projections = plans = opened = 0
    lease_seconds = 0.0
    error_sum = bias = 0.0
    summary_path = Path(run_dir) / "summary.json"
    summary = load_run_summary(run_dir) if summary_path.is_file() else {}
    # A projection covers one checkpoint on one node. A cluster-wide result
    # cannot be used to score a single node's projected local drain time.
    finish = summary.get("makespan_s")
    if (len(summary.get("per_node", {})) != 1 or len(summary.get("checkpoints", [])) != 1
            or summary.get("resumed_items") or summary.get("fault_recoveries")):
        finish = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):
                    break
                raise
            if row.get("type") != "affinity_decision":
                continue
            counts[row["choice"]] += 1
            if "family_plan" in row:
                plans += 1
                opened += sum(row["family_plan"]["counts"])
            if row["choice"] == "wait":
                continue
            # Horizon controllers predict one lease, not time to drain the
            # node. Older horizon traces contain no live progress count.
            if "live" not in row:
                projections += 1
                lease_seconds += row["predicted_s"]
                continue
            live += row["live"]
            active += row["active"]
            if finish is not None and row["active"]:
                error = row["predicted_s"] - (float(finish) - row["t_s"])
                samples += 1
                error_sum += abs(error)
                bias += error
    if not counts:
        return []
    lines = [
        (f"  Adaptive affinity  hits={counts['hit']}  cold={counts['cold']}  "
        f"splits={counts['split']}  wait_events={counts['wait']}"),
    ]
    if active or not projections:
        lines.append(f"    Live progress samples at dispatch={live}/{active}")
    if projections:
        lines.append(f"    Lease forecasts={projections}  mean={lease_seconds / projections:.3f}s")
    if plans:
        lines.append(f"    Joint plans={plans}  new copies={opened}")
    if samples:
        lines.append(
            f"    Remaining wall time  forecasts={samples}  "
            f"MAE={error_sum / samples:.3f}s  signed error={bias / samples:+.3f}s"
        )
    return lines
