"""Standalone CLI entry point for spawning a RoboSched Coordinator process."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robosched.backends.base import EvalBackend, load_python_backend
from robosched.backends.command import CommandBackend
from robosched.backends.roboscope import RoboScopeBackend
from robosched.core.planner import POLICIES
from robosched.runtime.coordinator import CoordinatorState, run_coordinator_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robosched coordinator",
        description="Run a standalone RoboSched Coordinator HTTP server.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--policy", choices=POLICIES, default="cost_aware_rebalance")
    parser.add_argument("--backend", choices=("roboscope", "python", "cmd"), default="roboscope")
    parser.add_argument("--python-backend", default=None)
    parser.add_argument("--backend-config-json", default="{}")
    parser.add_argument("--cmd", default=None, help="Shell command template for --backend cmd")
    parser.add_argument("--items-jsonl", type=Path, default=None, help="JSONL items file for --backend cmd")
    parser.add_argument("--cmd-cwd", type=Path, default=None)
    parser.add_argument("--cmd-timeout-s", type=float, default=None)
    parser.add_argument("--benchmark", default="libero")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--tasks", default=None)
    parser.add_argument("--runtime", type=Path, default=None)
    parser.add_argument("--expected-nodes", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pilot-episodes-per-task", type=int, default=1)
    parser.add_argument("--pilot-mode", choices=("streaming", "blocking"), default="streaming")
    parser.add_argument("--start-mode", choices=("barrier", "async"), default="barrier")
    parser.add_argument("--cost-cache", type=Path, default=None)
    parser.add_argument("--min-steal-gain-s", type=float, default=0.5)
    parser.add_argument("--locality-block-size", type=int, default=2)
    parser.add_argument("--rebalance-interval-s", type=float, default=15.0)
    parser.add_argument("--speculative-tail", action="store_true")
    parser.add_argument("--lease-timeout-s", type=float, default=60.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--auth-token", default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    backend: EvalBackend
    if args.backend == "roboscope":
        if args.runtime is None:
            raise ValueError("--runtime is required for --backend roboscope")
        backend = RoboScopeBackend(
            benchmark=args.benchmark,
            suite=args.suite,
            runtime_dir=args.runtime,
            episodes=args.episodes,
            tasks=args.tasks,
            output_dir=args.output_dir,
        )
    elif args.backend == "cmd":
        if not args.cmd:
            raise ValueError("--cmd is required for --backend cmd")
        backend = CommandBackend.from_args(
            cmd_template=args.cmd,
            items_jsonl=args.items_jsonl,
            tasks=args.tasks,
            episodes=args.episodes,
            cwd=args.cmd_cwd,
            timeout_s=args.cmd_timeout_s,
            benchmark=args.benchmark if args.benchmark != "libero" else "cmd",
            suite=args.suite if args.suite != "libero_10" else "default",
        )
    else:
        if not args.python_backend:
            raise ValueError("--python-backend is required for --backend python")
        cfg = json.loads(args.backend_config_json)
        backend = load_python_backend(args.python_backend, cfg)

    items = backend.list_items()
    state = CoordinatorState(
        policy=args.policy,
        items=items,
        expected_nodes=args.expected_nodes,
        output_dir=args.output_dir,
        backend=backend,
        pilot_episodes_per_task=args.pilot_episodes_per_task,
        pilot_mode=args.pilot_mode,
        start_mode=args.start_mode,
        cost_cache_path=args.cost_cache,
        min_steal_gain_s=args.min_steal_gain_s,
        locality_block_size=args.locality_block_size,
        rebalance_interval_s=args.rebalance_interval_s,
        speculative_tail=args.speculative_tail,
        lease_timeout_s=args.lease_timeout_s,
        resume=args.resume,
        auth_token=args.auth_token,
    )
    summary = run_coordinator_server(state, host=args.host, port=args.port)
    print(
        json.dumps(
            {
                "policy": summary.get("policy"),
                "pilot_mode": summary.get("pilot_mode"),
                "start_mode": summary.get("start_mode"),
                "makespan_s": summary.get("makespan_s"),
                "wall_total_s": summary.get("wall_total_s"),
                "pilot_s": summary.get("pilot_s"),
                "success_rate": summary.get("success_rate"),
                "tail_idle_ratio": summary.get("tail_idle_ratio"),
                "load_imbalance_factor": summary.get("load_imbalance_factor"),
                "rebalance_steals": summary.get("rebalance_steals"),
                "mid_run_rebalance_items": summary.get("mid_run_rebalance_items"),
                "speculative_wins": summary.get("speculative_wins"),
                "fault_recoveries": summary.get("fault_recoveries"),
                "resumed_items": summary.get("resumed_items"),
                "task_switches_total": summary.get("task_switches_total"),
                "coordinator_rpc": summary.get("coordinator_rpc"),
                "integrity": summary.get("integrity"),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
