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
    base_records = load_run_records(base_dir)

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
