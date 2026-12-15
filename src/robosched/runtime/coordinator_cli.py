"""Standalone CLI entry point for spawning a RoboSched Coordinator process."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robosched import profiling
from robosched.backends.base import EvalBackend, load_python_backend
from robosched.backends.command import CommandBackend
from robosched.backends.persistent_cmd import PersistentCommandBackend
from robosched.backends.roboscope import RoboScopeBackend
from robosched.core.planner import POLICIES, SPECULATIVE_MODES
from robosched.core.types import WorkItemSpec
from robosched.runtime.coordinator import CoordinatorState, run_coordinator_server


def _expand_items_for_checkpoints(
    base_items: list[WorkItemSpec],
    checkpoints_map: dict[str, str],
) -> list[WorkItemSpec]:
    """Expand canonical work items across multiple checkpoints for barrier-free continuous sweeps."""
    if not checkpoints_map:
        return base_items
    expanded: list[WorkItemSpec] = []
    ordinal = 0
    for ck_id in checkpoints_map:
        for it in base_items:
            expanded.append(
                WorkItemSpec(
                    ordinal=ordinal,
                    item_id=f"{ck_id}::{it.item_id}",
                    group_id=it.group_id,
                    payload=dict(it.payload),
                    expected_results=it.expected_results,
                    cost_hint=it.cost_hint,
                    checkpoint_id=ck_id,
                    suite_id=it.suite_id,
                    max_steps=it.max_steps,
                    policy_seed=it.effective_policy_seed(),
                    env_seed=it.effective_env_seed(),
                    deterministic=it.deterministic,
                )
            )
            ordinal += 1
    return expanded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robosched coordinator",
        description="Run a standalone RoboSched Coordinator HTTP/1.1 server.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--policy", choices=POLICIES, default="cost_aware_rebalance")
    parser.add_argument(
        "--backend",
        choices=("roboscope", "python", "cmd", "persistent-cmd", "vecenv", "openpi"),
        default="roboscope",
    )
    parser.add_argument("--python-backend", default=None)
    parser.add_argument("--backend-config-json", default="{}")
    parser.add_argument("--cmd", default=None, help="Shell command template for cmd / persistent-cmd")
    parser.add_argument("--items-jsonl", type=Path, default=None, help="JSONL items file")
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
    parser.add_argument("--affinity-tail", choices=("split", "wait", "adaptive", "joint", "horizon"), default="split")
    parser.add_argument("--rebalance-interval-s", type=float, default=15.0)
    parser.add_argument("--speculative-tail", action="store_true")
    parser.add_argument("--speculative-mode", choices=SPECULATIVE_MODES, default=None)
    parser.add_argument("--budget-mode", choices=("exact", "adaptive-savi", "finite-paired", "finite-logical"), default="exact")
    parser.add_argument("--max-flips", type=int, default=0)
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--savi-seed", type=int, default=None)
    parser.add_argument("--protocol-id", default="")
    parser.add_argument("--savi-alpha", type=float, default=0.05)
    parser.add_argument("--savi-top-k", type=int, default=1)
    parser.add_argument("--savi-min-rounds", type=int, default=4)
    parser.add_argument("--savi-target-half-width", type=float, default=None)
    parser.add_argument("--checkpoints-json", default="{}")
    parser.add_argument("--lease-timeout-s", type=float, default=60.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Log bounded host-side stage timings")
    parser.add_argument("--auth-token", default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    with profiling.process(args.profile):
        _main(args)


def _main(args: argparse.Namespace) -> None:

    if args.policy == "worker_affinity" and args.backend not in ("roboscope", "persistent-cmd"):
        raise ValueError("worker_affinity requires RoboScope Kit or persistent-cmd workers")
    if args.affinity_tail != "split" and args.policy != "worker_affinity":
        raise ValueError("--affinity-tail other than split requires worker_affinity")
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
    elif args.backend == "persistent-cmd":
        if not args.cmd:
            raise ValueError("--cmd is required for --backend persistent-cmd")
        backend = PersistentCommandBackend.from_args(
            cmd_template=args.cmd,
            items_jsonl=args.items_jsonl,
            tasks=args.tasks,
            episodes=args.episodes,
            cwd=args.cmd_cwd,
            timeout_s=args.cmd_timeout_s,
            benchmark=args.benchmark if args.benchmark != "libero" else "persistent-cmd",
            suite=args.suite if args.suite != "libero_10" else "default",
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
            raise ValueError(f"--python-backend is required for --backend {args.backend}")
        cfg = json.loads(args.backend_config_json)
        backend = load_python_backend(args.python_backend, cfg)

    checkpoints_map: dict[str, str] = json.loads(args.checkpoints_json or "{}")
    base_items = backend.list_items()
    items = _expand_items_for_checkpoints(base_items, checkpoints_map)

    state = profiling.call("coordinator.init", CoordinatorState,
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
        affinity_tail=args.affinity_tail,
        rebalance_interval_s=args.rebalance_interval_s,
        speculative_tail=args.speculative_tail,
        speculative_mode=args.speculative_mode,
        budget_mode=args.budget_mode,
        savi_alpha=args.savi_alpha,
        savi_seed=args.savi_seed,
        selection_only=args.selection_only,
        max_flips=args.max_flips,
        protocol_id=args.protocol_id,
        savi_top_k=args.savi_top_k,
        savi_min_rounds=args.savi_min_rounds,
        savi_target_half_width=args.savi_target_half_width,
        checkpoint_paths=checkpoints_map,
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
                "speculative_mode": summary.get("speculative_mode"),
                "budget_mode": summary.get("budget_mode"),
                "makespan_s": summary.get("makespan_s"),
                "wall_total_s": summary.get("wall_total_s"),
                "pilot_s": summary.get("pilot_s"),
                "success_rate": summary.get("success_rate"),
                "tail_idle_ratio": summary.get("tail_idle_ratio"),
                "load_imbalance_factor": summary.get("load_imbalance_factor"),
                "rebalance_steals": summary.get("rebalance_steals"),
                "mid_run_rebalance_items": summary.get("mid_run_rebalance_items"),
                "speculative_wins": summary.get("speculative_wins"),
                "pruned_items": summary.get("pruned_items"),
                "fault_recoveries": summary.get("fault_recoveries"),
                "resumed_items": summary.get("resumed_items"),
                "task_switches_total": summary.get("task_switches_total"),
                "checkpoint_switches_total": summary.get("checkpoint_switches_total"),
                "coordinator_rpc": summary.get("coordinator_rpc"),
                "integrity": summary.get("integrity"),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
