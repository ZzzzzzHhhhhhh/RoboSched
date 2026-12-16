"""Unified CLI for RoboSched v1.0.

Subcommands:
  doctor | run | sweep | analyze | gantt | report | latex | replay | drain | coordinator | agent
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from robosched import __version__
from robosched.core.affinity import AFFINITY_TAILS
from robosched.cli.pairs import audit_pairs
from robosched.cli.analyze import format_gantt, format_profile, print_analysis
from robosched.cli.doctor import run_doctor
from robosched.cli.launcher import parse_slowdown_spec, resolve_nodes, run_distributed
from robosched.cli.replay import run_replay_suite
from robosched.cli.report import format_latex_table, generate_html_report
from robosched.cli.slurm import generate_slurm_script, write_slurm_script
from robosched.core.planner import POLICIES, SPECULATIVE_MODES
from robosched.runtime import agent as agent_cli
from robosched.runtime import coordinator_cli
from robosched.runtime.transport import http_json


def _load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required to load .yaml configs (or use a .json config file)."
            ) from exc
        return dict(yaml.safe_load(text) or {})
    return dict(json.loads(text))


def _pick(cli_val: Any, cfg: dict[str, Any], key: str, default: Any) -> Any:
    if cli_val is not None:
        return cli_val
    if key in cfg and cfg[key] is not None:
        return cfg[key]
    return default


def _pick_path(cli_val: Path | None, cfg: dict[str, Any], key: str, default: Path | None = None) -> Path | None:
    val = _pick(cli_val, cfg, key, default)
    return Path(val) if val is not None else None


def _add_common_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=None, help="Optional JSON/YAML run config")
    p.add_argument("--policy", choices=POLICIES, default=None)
    p.add_argument(
        "--backend",
        choices=("roboscope", "python", "cmd", "persistent-cmd", "vecenv", "openpi"),
        default=None,
    )
    # Python backend options
    p.add_argument("--python-backend", default=None)
    p.add_argument("--backend-config-json", default=None)
    # Command / Persistent-Command backend options
    p.add_argument("--cmd", default=None, help="Shell command template for cmd / persistent-cmd")
    p.add_argument("--items-jsonl", type=Path, default=None, help="JSONL items file")
    p.add_argument("--cmd-cwd", type=Path, default=None)
    p.add_argument("--cmd-timeout-s", type=float, default=None)
    # RoboScope backend & task options
    p.add_argument("--benchmark", default=None)
    p.add_argument("--suite", default=None)
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--tasks", default=None)
    p.add_argument("--runtime", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--policy-cmd", default=None)
    p.add_argument("--policy-cwd", type=Path, default=None)
    p.add_argument("--eval-mode", choices=("strict", "fast"), default=None)
    # Execution & topology options
    p.add_argument("--python-exec", default=None)
    p.add_argument("--remote-python-exec", default=None)
    p.add_argument("--extra-pythonpath", action="append", default=[])
    p.add_argument("--node", action="append", default=[], help="node_id:gpu:K:g[:cpuset] or ssh://host/...")
    p.add_argument("--gpus", default=None, help="'auto' or comma-separated GPU IDs e.g. 0,1,2,3")
    p.add_argument("--max-gpus", type=int, default=None)
    p.add_argument("--model-vram-gib", type=float, default=None)
    p.add_argument("--reserve-vram-gib", type=float, default=None)
    p.add_argument("--tune-concurrency", action="store_true", default=None,
                   help="Compare two live lease caps on long, exact, single-model RoboScope runs")
    p.add_argument("--elastic-gpu", action="store_true", default=None)
    p.add_argument("--port", type=int, default=None)
    # Scheduler, statistical & resilience options
    p.add_argument("--pilot-episodes-per-task", type=int, default=None)
    p.add_argument("--pilot-mode", choices=("streaming", "blocking"), default=None)
    p.add_argument("--start-mode", choices=("barrier", "async"), default=None)
    p.add_argument("--cost-cache", type=Path, default=None)
    p.add_argument("--min-steal-gain-s", type=float, default=None)
    p.add_argument("--locality-block-size", type=int, default=None)
    p.add_argument("--affinity-tail", choices=AFFINITY_TAILS, default=None,
                   help="Capacity estimates resident work. Occupancy also controls concurrent admissions")
    p.add_argument("--rebalance-interval-s", type=float, default=None)
    p.add_argument("--speculative-tail", action="store_true", default=None)
    p.add_argument("--speculative-mode", choices=SPECULATIVE_MODES, default=None)
    p.add_argument("--budget-mode", choices=("exact", "adaptive-savi", "finite-paired", "finite-logical"), default=None)
    p.add_argument("--max-flips", type=int, default=None, help="Worst-case binary disagreements per checkpoint for finite-logical")
    p.add_argument("--selection-only", action="store_true", default=None, help="Drain existing leases after identifying top-k")
    p.add_argument("--savi-seed", type=int, default=None, help="Randomization seed for fixed tables")
    p.add_argument("--protocol-id", default=None, help="Immutable model/data/code revision or content digest")
    p.add_argument("--savi-alpha", type=float, default=None)
    p.add_argument("--savi-top-k", type=int, default=None)
    p.add_argument("--savi-min-rounds", type=int, default=None)
    p.add_argument("--savi-target-half-width", type=float, default=None)
    p.add_argument("--stage-checkpoint-shm", action="store_true", default=None)
    p.add_argument("--lease-timeout-s", type=float, default=None)
    p.add_argument("--heartbeat-interval-s", type=float, default=None)
    p.add_argument("--local-scratch", type=Path, default=None)
    p.add_argument("--slowdown", action="append", default=[], help="node_id:after_s:target_K")
    p.add_argument("--allow-node-crash", action="store_true", default=None)
    p.add_argument("--profile", action="store_true", default=None, help="Write profile.json with per-process stage timings")
    p.add_argument("--resume", action="store_true", default=None)
    p.add_argument("--status-interval-s", type=float, default=None)


def _resolve_run_kwargs(args: argparse.Namespace, cfg: dict[str, Any]) -> dict[str, Any]:
    backend_cfg_raw = args.backend_config_json
    if backend_cfg_raw is None:
        cfg_b = cfg.get("backend_config")
        if isinstance(cfg_b, dict):
            backend_cfg_raw = json.dumps(cfg_b)
        else:
            backend_cfg_raw = str(cfg.get("backend_config_json", "{}"))
    extra_pp = args.extra_pythonpath or list(cfg.get("extra_pythonpath") or [])
    slow_specs = args.slowdown or list(cfg.get("slowdowns") or [])
    slow_map = {nid: (a, k) for nid, a, k in (parse_slowdown_spec(s) for s in slow_specs)}
    resolved_backend = _pick(args.backend, cfg, "backend", "roboscope")
    default_bench = "libero" if resolved_backend == "roboscope" else resolved_backend
    default_suite = "libero_10" if resolved_backend == "roboscope" else "default"
    return {
        "policy": _pick(args.policy, cfg, "policy", "cost_aware_rebalance"),
        "backend": resolved_backend,
        "python_exec": _pick(args.python_exec, cfg, "python_exec", None),
        "remote_python_exec": _pick(args.remote_python_exec, cfg, "remote_python_exec", None),
        "extra_pythonpath": extra_pp,
        "benchmark": _pick(args.benchmark, cfg, "benchmark", default_bench),
        "suite": _pick(args.suite, cfg, "suite", default_suite),
        "episodes": int(_pick(args.episodes, cfg, "episodes", 10)),
        "tasks": _pick(args.tasks, cfg, "tasks", None),
        "runtime_dir": _pick_path(args.runtime, cfg, "runtime"),
        "checkpoint": _pick_path(args.checkpoint, cfg, "checkpoint"),
        "policy_cmd": _pick(args.policy_cmd, cfg, "policy_cmd", None),
        "policy_cwd": _pick_path(args.policy_cwd, cfg, "policy_cwd", Path(".")),
        "eval_mode": _pick(args.eval_mode, cfg, "eval_mode", "fast"),
        "python_backend": _pick(args.python_backend, cfg, "python_backend", None),
        "backend_config_json": backend_cfg_raw,
        "cmd_template": _pick(args.cmd, cfg, "cmd", None),
        "items_jsonl": _pick_path(args.items_jsonl, cfg, "items_jsonl"),
        "cmd_cwd": _pick_path(args.cmd_cwd, cfg, "cmd_cwd"),
        "cmd_timeout_s": _pick(args.cmd_timeout_s, cfg, "cmd_timeout_s", None),
        "port": int(_pick(args.port, cfg, "port", 0)),
        "pilot_episodes_per_task": int(_pick(args.pilot_episodes_per_task, cfg, "pilot_episodes_per_task", 1)),
        "pilot_mode": _pick(args.pilot_mode, cfg, "pilot_mode", "streaming"),
        "start_mode": _pick(args.start_mode, cfg, "start_mode", "barrier"),
        "cost_cache": _pick_path(args.cost_cache, cfg, "cost_cache"),
        "min_steal_gain_s": float(_pick(args.min_steal_gain_s, cfg, "min_steal_gain_s", 0.5)),
        "affinity_tail": _pick(args.affinity_tail, cfg, "affinity_tail", "split"),
        "locality_block_size": int(_pick(args.locality_block_size, cfg, "locality_block_size", 2)),
        "rebalance_interval_s": float(_pick(args.rebalance_interval_s, cfg, "rebalance_interval_s", 15.0)),
        "speculative_tail": bool(_pick(args.speculative_tail, cfg, "speculative_tail", False)),
        "speculative_mode": _pick(args.speculative_mode, cfg, "speculative_mode", None),
        "budget_mode": _pick(args.budget_mode, cfg, "budget_mode", "exact"),
        "max_flips": int(_pick(args.max_flips, cfg, "max_flips", 0)),
        "selection_only": bool(_pick(args.selection_only, cfg, "selection_only", False)),
        "savi_seed": _pick(args.savi_seed, cfg, "savi_seed", None),
        "protocol_id": _pick(args.protocol_id, cfg, "protocol_id", ""),
        "savi_alpha": float(_pick(args.savi_alpha, cfg, "savi_alpha", 0.05)),
        "savi_top_k": int(_pick(args.savi_top_k, cfg, "savi_top_k", 1)),
        "savi_min_rounds": int(_pick(args.savi_min_rounds, cfg, "savi_min_rounds", 4)),
        "savi_target_half_width": _pick(args.savi_target_half_width, cfg, "savi_target_half_width", None),
        "tune_concurrency": bool(_pick(args.tune_concurrency, cfg, "tune_concurrency", False)),
        "elastic_gpu": bool(_pick(args.elastic_gpu, cfg, "elastic_gpu", False)),
        "reserve_vram_gib": float(_pick(args.reserve_vram_gib, cfg, "reserve_vram_gib", 4.0)),
        "stage_checkpoint_shm": bool(_pick(args.stage_checkpoint_shm, cfg, "stage_checkpoint_shm", False)),
        "lease_timeout_s": float(_pick(args.lease_timeout_s, cfg, "lease_timeout_s", 60.0)),
        "heartbeat_interval_s": float(_pick(args.heartbeat_interval_s, cfg, "heartbeat_interval_s", 2.0)),
        "resume": bool(_pick(args.resume, cfg, "resume", False)),
        "profile": bool(_pick(args.profile, cfg, "profile", False)),
        "local_scratch_root": _pick_path(args.local_scratch, cfg, "local_scratch"),
        "slowdowns": slow_map,
        "allow_node_crash": bool(_pick(args.allow_node_crash, cfg, "allow_node_crash", False)),
        "status_interval_s": float(_pick(args.status_interval_s, cfg, "status_interval_s", 10.0)),
    }


def _unique_checkpoint_labels(checkpoints: list[str]) -> list[str]:
    """Derive collision-free readable labels even when checkpoints share basenames (e.g. best.pt)."""
    paths = [Path(c) for c in checkpoints]
    raw_names = [p.name or f"ckpt_{i}" for i, p in enumerate(paths)]
    counts: dict[str, int] = {}
    for n in raw_names:
        counts[n] = counts.get(n, 0) + 1
    labels: list[str] = []
    seen: set[str] = set()
    for i, (p, name) in enumerate(zip(paths, raw_names)):
        if counts[name] == 1:
            cand = name
        else:
            parent = p.parent.name
            cand = f"{parent}__{name}" if parent and parent not in (".", "/") else f"ckpt{i}__{name}"
        if cand in seen:
            cand = f"{i:02d}__{cand}"
        seen.add(cand)
        labels.append(cand)
    return labels


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "rua":
        from robosched.rua.cli import main as rua_main

        rua_main(raw_argv[1:])
        return
    if raw_argv and raw_argv[0] == "coordinator":
        coordinator_cli.main(raw_argv[1:])
        return
    if raw_argv and raw_argv[0] == "agent":
        agent_cli.main(raw_argv[1:])
        return

    parser = argparse.ArgumentParser(
        prog="robosched",
        description="Schedule and audit robot-use agent evaluations and distributed rollouts.",
    )
    parser.add_argument("--version", action="version", version=f"robosched {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("rua", help="Plan, run and compare HexaShell robot-use agent evaluations")

    # 1. doctor
    p_doc = sub.add_parser("doctor", help="Run preflight GPU/disk/runtime/SSH health checks")
    p_doc.add_argument("--local-scratch", type=Path, default=None)
    p_doc.add_argument("--runtime", type=Path, default=None)
    p_doc.add_argument("--checkpoint", type=Path, default=None)
    p_doc.add_argument("--model-vram-gib", type=float, default=8.0)
    p_doc.add_argument("--reserve-vram-gib", type=float, default=6.0)
    p_doc.add_argument("--max-gpus", type=int, default=4)
    p_doc.add_argument("--ssh-host", action="append", default=[])

    # 2. run
    p_run = sub.add_parser("run", help="Launch a single distributed evaluation run")
    _add_common_run_args(p_run)
    p_run.add_argument("--output-dir", type=Path, default=None)

    # 3. sweep
    p_sw = sub.add_parser(
        "sweep",
        help="Run a multi-checkpoint sweep (supports --continuous barrier-free pipelining + SAVI)",
    )
    _add_common_run_args(p_sw)
    p_sw.add_argument("--checkpoints", nargs="+", required=True, help="List of checkpoint paths")
    p_sw.add_argument("--suites", nargs="+", default=None, help="Optional list of suites")
    p_sw.add_argument("--output-root", type=Path, required=True)
    p_sw.add_argument(
        "--continuous",
        action="store_true",
        help="Run all checkpoints inside one barrier-free Coordinator with warm worker pools & SAVI support",
    )

    p_pairs = sub.add_parser("audit-pairs", help="Check paired terminal outcomes against a full reference")
    p_pairs.add_argument("reference", type=Path)
    p_pairs.add_argument("candidate", type=Path)
    p_pairs.add_argument("--out", type=Path)
    p_pairs.add_argument("--require-trajectory", action="store_true",
                         help="Exit nonzero unless all audited inputs, actions, states and outcomes match")

    # 4. analyze
    p_ana = sub.add_parser("analyze", help="Compare completed runs and audit integrity/agreement")
    p_ana.add_argument("run_dirs", nargs="+", type=Path)
    p_ana.add_argument("--baseline", type=Path, default=None)
    p_ana.add_argument("--profile", action="store_true", help="Read per-process timings from profile.json")

    # 5. gantt
    p_gan = sub.add_parser("gantt", help="Render ASCII Gantt timeline for one or more runs")
    p_gan.add_argument("run_dirs", nargs="+", type=Path)
    p_gan.add_argument("--width", type=int, default=52)

    # 6. report (HTML/SVG visual diagnostic report)
    p_rpt = sub.add_parser("report", help="Generate standalone HTML/SVG Gantt, batch-occupancy & bimodal report")
    p_rpt.add_argument("run_dirs", nargs="+", type=Path)
    p_rpt.add_argument("--baseline", type=Path, default=None)
    p_rpt.add_argument("--out", type=Path, default=Path("robosched_report.html"))

    # 7. latex (Paper-ready LaTeX booktabs table)
    p_tex = sub.add_parser("latex", help="Export publication-ready LaTeX booktabs comparison table")
    p_tex.add_argument("run_dirs", nargs="+", type=Path)
    p_tex.add_argument("--baseline", type=Path, default=None)
    p_tex.add_argument("--caption", default="Distributed evaluation scheduling comparison.")
    p_tex.add_argument("--label", default="tab:robosched_main")

    # 8. replay
    p_rep = sub.add_parser("replay", help="Run calibrated discrete-event replay, bias audit & 256-GPU scaling")
    p_rep.add_argument("--records", type=Path, default=None, help="Optional records.json (defaults to bimodal synthetic)")
    p_rep.add_argument("--episodes-per-task", type=int, default=50)
    p_rep.add_argument("--seed", type=int, default=42)
    p_rep.add_argument("--switch-overhead-s", type=float, default=2.0)
    p_rep.add_argument("--bias-audit", action="store_true", help="Run stochastic speculative selection-bias audit")
    p_rep.add_argument("--sweep-sim", action="store_true", help="Compare Serial vs Continuous Exact vs SAVI sweep")
    p_rep.add_argument("--scale-gpus", default=None, help="Comma-separated GPU counts e.g. 4,16,64,128,256")
    p_rep.add_argument("--export-json", type=Path, default=None)

    # 9. drain
    p_drn = sub.add_parser("drain", help="Gracefully drain a live NodeAgent on a running job")
    p_drn.add_argument("--coordinator-url", required=True)
    p_drn.add_argument("--node-id", required=True)
    p_drn.add_argument("--auth-token", default=None)

    # 10. slurm (Multi-node Slurm sbatch job generator)
    p_sl = sub.add_parser("slurm", help="Generate a ready-to-submit multi-node Slurm sbatch script")
    p_sl.add_argument("--job-name", default="robosched-eval")
    p_sl.add_argument("--partition", default="gpu")
    p_sl.add_argument("--nodes", type=int, default=2)
    p_sl.add_argument("--gpus-per-node", type=int, default=8)
    p_sl.add_argument("--cpus-per-gpu", type=int, default=8)
    p_sl.add_argument("--time", dest="time_limit", default="02:00:00")
    p_sl.add_argument(
        "--backend",
        choices=("roboscope", "persistent-cmd", "cmd", "vecenv", "openpi"),
        default="persistent-cmd",
    )
    p_sl.add_argument("--policy", choices=POLICIES, default="cost_aware_rebalance")
    p_sl.add_argument("--output-dir", default="runs/slurm_eval")
    p_sl.add_argument("--concurrency", type=int, default=8)
    p_sl.add_argument("--port", type=int, default=19450)
    p_sl.add_argument("--tasks", default="task0,task1,task2,task3")
    p_sl.add_argument("--episodes", type=int, default=50)
    p_sl.add_argument("--cmd", default="python worker.py")
    p_sl.add_argument("--benchmark", default="libero")
    p_sl.add_argument("--suite", default="libero_goal")
    p_sl.add_argument("--runtime", default=None)
    p_sl.add_argument("--checkpoint", default=None)
    p_sl.add_argument("--policy-cmd", default=None)
    p_sl.add_argument("--budget-mode", choices=("exact", "adaptive-savi", "finite-paired", "finite-logical"), default="exact")
    p_sl.add_argument("--speculative-mode", choices=SPECULATIVE_MODES, default="seed_coupled")
    p_sl.add_argument("--no-elastic-gpu", action="store_true")
    p_sl.add_argument("--python-exec", default="python3")
    p_sl.add_argument("--out", type=Path, default=None, help="Output .sbatch file (prints to stdout if omitted)")

    # 11-12. Standalone subcommands
    sub.add_parser("coordinator", help="Run standalone Coordinator HTTP/1.1 server (multi-site / Slurm)")
    sub.add_parser("agent", help="Run standalone NodeAgent process (multi-site / Slurm)")

    args = parser.parse_args(raw_argv)

    if args.command == "doctor":
        run_doctor(
            local_scratch=args.local_scratch,
            runtime_dir=args.runtime,
            checkpoint=args.checkpoint,
            model_vram_gib=args.model_vram_gib,
            reserve_vram_gib=args.reserve_vram_gib,
            max_gpus=args.max_gpus,
            ssh_hosts=args.ssh_host,
        )
    elif args.command == "run":
        cfg = _load_config(args.config)
        out_dir = _pick_path(args.output_dir, cfg, "output_dir")
        if out_dir is None:
            raise ValueError("--output-dir (or 'output_dir' in --config) is required")
        nodes = resolve_nodes(
            node_specs=args.node or cfg.get("nodes"),
            gpus=args.gpus if args.gpus is not None else cfg.get("gpus"),
            max_gpus=int(_pick(args.max_gpus, cfg, "max_gpus", 4)),
            model_vram_gib=float(_pick(args.model_vram_gib, cfg, "model_vram_gib", 8.0)),
            reserve_vram_gib=float(_pick(args.reserve_vram_gib, cfg, "reserve_vram_gib", 6.0)),
        )
        run_kwargs = _resolve_run_kwargs(args, cfg)
        run_distributed(output_dir=out_dir, nodes=nodes, **run_kwargs)
    elif args.command == "sweep":
        cfg = _load_config(args.config)
        nodes = resolve_nodes(
            node_specs=args.node or cfg.get("nodes"),
            gpus=args.gpus if args.gpus is not None else cfg.get("gpus"),
            max_gpus=int(_pick(args.max_gpus, cfg, "max_gpus", 4)),
            model_vram_gib=float(_pick(args.model_vram_gib, cfg, "model_vram_gib", 8.0)),
            reserve_vram_gib=float(_pick(args.reserve_vram_gib, cfg, "reserve_vram_gib", 6.0)),
        )
        base_kwargs = _resolve_run_kwargs(args, cfg)
        suites = args.suites or [base_kwargs["suite"]]
        labels = _unique_checkpoint_labels(list(args.checkpoints))
        if (base_kwargs["budget_mode"].startswith("finite-") or base_kwargs["selection_only"]) and not args.continuous:
            parser.error("fixed-table screening requires --continuous")
        if args.continuous:
            ck_map = {lbl: str(c) for lbl, c in zip(labels, args.checkpoints)}
            for s in suites:
                out_dir = args.output_root / f"continuous__{s}"
                print(
                    f"\n>>> CONTINUOUS SWEEP: {len(ck_map)} checkpoints suite={s} "
                    f"budget={base_kwargs['budget_mode']}"
                )
                kw = dict(base_kwargs)
                kw["suite"] = s
                kw["checkpoints_map"] = ck_map
                kw["checkpoint"] = Path(args.checkpoints[0])
                run_distributed(output_dir=out_dir, nodes=nodes, **kw)
        else:
            cache_by_suite: dict[str, Path] = {}
            if base_kwargs["cost_cache"]:
                for s in suites:
                    cache_by_suite[s] = base_kwargs["cost_cache"]
            for lbl, ckpt_str in zip(labels, args.checkpoints):
                ckpt = Path(ckpt_str)
                for s in suites:
                    run_name = f"{lbl}__{s}"
                    out_dir = args.output_root / run_name
                    print(f"\n>>> SWEEP: checkpoint={lbl} suite={s} cache={cache_by_suite.get(s)}")
                    kw = dict(base_kwargs)
                    kw["suite"] = s
                    kw["checkpoint"] = ckpt
                    kw["cost_cache"] = cache_by_suite.get(s)
                    run_distributed(output_dir=out_dir, nodes=nodes, **kw)
                    cache_by_suite[s] = out_dir / "cost_cache.json"
    elif args.command == "audit-pairs":
        paired = audit_pairs(args.reference, args.candidate)
        if args.out:
            args.out.write_text(json.dumps(paired, indent=2) + "\n", encoding="utf-8")
            paired.pop("groups")
        print(json.dumps(paired, indent=2))
        if args.require_trajectory and not paired["trajectory_verified"]:
            raise SystemExit(1)
    elif args.command == "analyze":
        if args.profile:
            for run_dir in args.run_dirs:
                print(format_profile(run_dir))
        else:
            print_analysis(args.run_dirs, baseline_dir=args.baseline)
    elif args.command == "gantt":
        for d in args.run_dirs:
            print(format_gantt(d, width=args.width))
            print()
    elif args.command == "report":
        out_p = generate_html_report(args.run_dirs, args.out, baseline_dir=args.baseline)
        print(f"Wrote interactive HTML report to {out_p}")
    elif args.command == "latex":
        print(
            format_latex_table(
                args.run_dirs,
                baseline_dir=args.baseline,
                caption=args.caption,
                label=args.label,
            )
        )
    elif args.command == "replay":
        gpu_list = (
            [int(x.strip()) for x in args.scale_gpus.split(",") if x.strip()]
            if args.scale_gpus
            else None
        )
        run_replay_suite(
            records_path=args.records,
            episodes_per_task=args.episodes_per_task,
            seed=args.seed,
            switch_overhead_s=args.switch_overhead_s,
            run_bias_audit=args.bias_audit,
            run_sweep_sim=args.sweep_sim,
            scale_gpus=gpu_list,
            export_json=args.export_json,
        )
    elif args.command == "drain":
        out = http_json(
            f"{args.coordinator_url.rstrip('/')}/drain",
            {"node_id": args.node_id},
            auth_token=args.auth_token,
        )
        print(json.dumps(out, indent=2))
    elif args.command == "slurm":
        script = generate_slurm_script(
            job_name=args.job_name,
            partition=args.partition,
            nodes=args.nodes,
            gpus_per_node=args.gpus_per_node,
            cpus_per_gpu=args.cpus_per_gpu,
            time_limit=args.time_limit,
            backend=args.backend,
            policy=args.policy,
            output_dir=args.output_dir,
            concurrency=args.concurrency,
            port=args.port,
            tasks=args.tasks,
            episodes=args.episodes,
            cmd=args.cmd,
            benchmark=args.benchmark,
            suite=args.suite,
            runtime=args.runtime,
            checkpoint=args.checkpoint,
            policy_cmd=args.policy_cmd,
            elastic_gpu=not args.no_elastic_gpu,
            budget_mode=args.budget_mode,
            speculative_mode=args.speculative_mode,
            python_exec=args.python_exec,
        )
        write_slurm_script(args.out, script)


if __name__ == "__main__":
    main()
