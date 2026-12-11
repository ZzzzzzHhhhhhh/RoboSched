"""Execution NodeAgent for RoboSched v1.0.

Features:
- Supports `roboscope`, `persistent-cmd` (zero model reload), `cmd`, and `python` backends
- Live intra-episode step progress piggybacked onto Coordinator heartbeats (Censored-Bimodal ERT)
- Optional closed-loop GPU headroom telemetry (`--elastic-gpu`) dynamically modulating K_m(t)
- Barrier-free mid-run checkpoint hot-swapping (`switch_checkpoint`) keeping sim workers warm
- Shallow local lease buffer (B_m = K_m) so unstarted work stays stealable & recoverable
- Clean HTTP/1.1 Keep-Alive connection teardown on exit
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import socket
import threading
import time
import urllib.error
from pathlib import Path
from typing import Any, Callable

from robosched.backends.base import EvalBackend, load_python_backend
from robosched.backends.command import CommandBackend
from robosched.backends.persistent_cmd import PersistentCommandBackend
from robosched.backends.roboscope import RoboScopeBackend
from robosched.core.types import WorkItemSpec
from robosched.runtime.telemetry import GPUTelemetryController
from robosched.runtime.transport import close_http_pool_thread, http_json


def _parse_cpu_list(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _count_files(directory: Path, pattern: str = "*.json") -> int:
    return sum(1 for _ in directory.glob(pattern))


def _start_heartbeat_thread(
    *,
    base_url: str,
    node_id: str,
    interval_s: float,
    stop_event: threading.Event,
    coord_complete: threading.Event | None = None,
    auth_token: str | None = None,
    progress_snapshot_fn: Callable[[], dict[str, list[Any]]] | None = None,
    telemetry_snapshot_fn: Callable[[], dict[str, Any]] | None = None,
    active_checkpoint_fn: Callable[[], str | None] | None = None,
) -> threading.Thread:
    def _loop() -> None:
        try:
            while not stop_event.wait(max(0.4, interval_s)):
                body: dict[str, Any] = {"node_id": node_id}
                if progress_snapshot_fn is not None:
                    prog = progress_snapshot_fn()
                    if prog:
                        body["progress"] = prog
                if telemetry_snapshot_fn is not None:
                    tel = telemetry_snapshot_fn()
                    if tel:
                        body["telemetry"] = tel
                if active_checkpoint_fn is not None:
                    ck = active_checkpoint_fn()
                    if ck:
                        body["active_checkpoint"] = ck
                try:
                    resp = http_json(
                        f"{base_url}/heartbeat",
                        body,
                        timeout_s=10.0,
                        auth_token=auth_token,
                    )
                    if coord_complete is not None and resp.get("phase") == "complete":
                        coord_complete.set()
                except Exception:
                    pass
        finally:
            close_http_pool_thread()

    th = threading.Thread(target=_loop, daemon=True)
    th.start()
    return th


def run_python_agent(
    *,
    backend: EvalBackend,
    node_id: str,
    base_url: str,
    gpu_device: str,
    concurrency: int,
    replicas: int,
    cpu_cores: int | None,
    scratch_dir: Path,
    poll_interval_s: float = 0.02,
    heartbeat_interval_s: float = 2.0,
    auth_token: str | None = None,
    slowdown_after_s: float | None = None,
    slowdown_concurrency: int | None = None,
    elastic_gpu: bool = False,
    reserve_vram_gib: float = 4.0,
    telemetry_controller: GPUTelemetryController | None = None,
) -> dict[str, int]:
    """Run a NodeAgent backed by `EvalBackend.execute_item()` (`python`, `cmd`, `persistent-cmd`, `openpi`)."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    reg = http_json(
        f"{base_url}/register",
        {
            "node_id": node_id,
            "gpu_device": gpu_device,
            "concurrency": concurrency,
            "replicas": replicas,
            "cpu_cores": cpu_cores,
            "host": socket.gethostname(),
        },
        auth_token=auth_token,
    )
    print(
        f"[{node_id}] registered {backend.name} backend gpu={gpu_device} K={concurrency} "
        f"policy={reg.get('policy')}",
        flush=True,
    )
    if reg.get("phase") == "complete":
        print(f"[{node_id}] coordinator already complete; exiting cleanly.", flush=True)
        close_http_pool_thread()
        return {"reported": 0, "pull_rpcs": 0, "complete_rpcs": 0}

    progress_lock = threading.Lock()
    inflight_progress: dict[str, list[Any]] = {}
    active_ck_box = [
        (reg.get("checkpoints") or ["default"])[0]
        if isinstance(reg.get("checkpoints"), list) and reg.get("checkpoints")
        else "default"
    ]

    def _on_progress(item_id: str, step: int, max_steps: int | None) -> None:
        with progress_lock:
            inflight_progress[item_id] = [int(step), max_steps]

    def _progress_snapshot() -> dict[str, list[Any]]:
        with progress_lock:
            return dict(inflight_progress)

    backend.set_progress_callback(_on_progress)

    tel_ctrl = telemetry_controller
    if tel_ctrl is None and elastic_gpu:
        tel_ctrl = GPUTelemetryController(
            gpu_device=gpu_device,
            max_concurrency=concurrency,
            reserve_vram_gib=reserve_vram_gib,
            poll_interval_s=max(1.0, heartbeat_interval_s),
        )
    if tel_ctrl is not None:
        tel_ctrl.start()

    stop_hb = threading.Event()
    coord_complete = threading.Event()
    _start_heartbeat_thread(
        base_url=base_url,
        node_id=node_id,
        interval_s=heartbeat_interval_s,
        stop_event=stop_hb,
        coord_complete=coord_complete,
        auth_token=auth_token,
        progress_snapshot_fn=_progress_snapshot,
        telemetry_snapshot_fn=(tel_ctrl.telemetry_payload if tel_ctrl is not None else None),
        active_checkpoint_fn=lambda: active_ck_box[0],
    )

    pull_rpcs = 0
    complete_rpcs = 0
    reported = 0
    node_setup_done = False
    try:
        backend.setup_node(
            gpu_device=gpu_device,
            concurrency=concurrency,
            scratch_dir=scratch_dir,
        )
        node_setup_done = True
        while True:
            resp = http_json(
                f"{base_url}/ready", {"node_id": node_id}, auth_token=auth_token
            )
            if resp.get("phase") == "complete":
                coord_complete.set()
                break
            if resp.get("go"):
                break
            time.sleep(0.05)

        start_ts = time.monotonic()
        done_from_coord = coord_complete.is_set()
        free_workers = list(range(concurrency))
        inflight: dict[concurrent.futures.Future[dict[str, Any]], tuple[int, str]] = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            while not coord_complete.is_set():
                # 1. Collect completed futures.
                finished_futs = [f for f in inflight if f.done()]
                for f in finished_futs:
                    wid, iid_done = inflight.pop(f)
                    free_workers.append(wid)
                    with progress_lock:
                        inflight_progress.pop(iid_done, None)
                    result_dict = f.result()
                    try:
                        cresp = http_json(
                            f"{base_url}/complete",
                            {"node_id": node_id, "result": result_dict},
                            auth_token=auth_token,
                        )
                    except urllib.error.URLError:
                        if coord_complete.is_set() or done_from_coord:
                            coord_complete.set()
                            break
                        raise
                    reported += 1
                    complete_rpcs += 1
                    if cresp.get("phase") == "complete":
                        coord_complete.set()
                        break
                if coord_complete.is_set():
                    break

                # 2. Compute effective concurrency (combines elastic GPU telemetry & slowdown hooks).
                eff_k = concurrency
                if tel_ctrl is not None:
                    eff_k = min(eff_k, tel_ctrl.effective_target_concurrency())
                if (
                    slowdown_after_s is not None
                    and slowdown_concurrency is not None
                    and (time.monotonic() - start_ts) >= slowdown_after_s
                ):
                    eff_k = max(1, min(eff_k, slowdown_concurrency))

                # 3. Refill up to eff_k.
                if not done_from_coord:
                    need = eff_k - len(inflight)
                    if need > 0 and free_workers:
                        try:
                            resp = http_json(
                                f"{base_url}/pull",
                                {"node_id": node_id, "want": min(need, len(free_workers))},
                                auth_token=auth_token,
                            )
                        except urllib.error.URLError:
                            if coord_complete.is_set():
                                break
                            raise
                        pull_rpcs += 1
                        action = resp.get("action")
                        if resp.get("phase") == "complete":
                            coord_complete.set()
                            break
                        if action == "assign":
                            sw = resp.get("switch_checkpoint")
                            if isinstance(sw, dict) and sw.get("checkpoint_id"):
                                # Drain any in-flight work from previous checkpoint before hot-swapping weights.
                                for f_old in list(inflight):
                                    wid_old, iid_old = inflight.pop(f_old)
                                    free_workers.append(wid_old)
                                    with progress_lock:
                                        inflight_progress.pop(iid_old, None)
                                    res_old = f_old.result()
                                    http_json(
                                        f"{base_url}/complete",
                                        {"node_id": node_id, "result": res_old},
                                        auth_token=auth_token,
                                    )
                                    reported += 1
                                    complete_rpcs += 1
                                new_ck = str(sw["checkpoint_id"])
                                backend.switch_checkpoint(new_ck, sw.get("checkpoint_path"))
                                active_ck_box[0] = new_ck
                            for raw_it in resp.get("items", []):
                                spec = WorkItemSpec.from_dict(raw_it)
                                wid = free_workers.pop(0)
                                fut = pool.submit(
                                    backend.execute_item,
                                    spec,
                                    worker_id=wid,
                                    gpu_device=gpu_device,
                                    scratch_dir=scratch_dir,
                                )
                                inflight[fut] = (wid, spec.item_id)
                        elif action == "done":
                            done_from_coord = True
                        elif action == "wait":
                            time.sleep(0.01)

                if done_from_coord and not inflight:
                    break
                time.sleep(poll_interval_s)
    finally:
        stop_hb.set()
        if tel_ctrl is not None:
            tel_ctrl.stop()
        if node_setup_done:
            backend.teardown_node()
        close_http_pool_thread()

    print(
        f"[{node_id}] finished cleanly: reported={reported} "
        f"pull_rpcs={pull_rpcs} complete_rpcs={complete_rpcs}",
        flush=True,
    )
    return {"reported": reported, "pull_rpcs": pull_rpcs, "complete_rpcs": complete_rpcs}


def run_roboscope_agent(
    *,
    backend: RoboScopeBackend,
    node_id: str,
    base_url: str,
    gpu_device: str,
    concurrency: int,
    replicas: int,
    base_port: int,
    policy_cmd: str,
    policy_cwd: Path,
    scratch_dir: Path,
    cpu_cores: int | None,
    poll_interval_s: float = 0.015,
    heartbeat_interval_s: float = 3.0,
    ready_timeout_s: float = 600.0,
    eval_mode: str = "fast",
    auth_token: str | None = None,
    slowdown_after_s: float | None = None,
    slowdown_concurrency: int | None = None,
    elastic_gpu: bool = False,
    reserve_vram_gib: float = 4.0,
) -> dict[str, int]:
    """Run a NodeAgent backed by a native RoboScope Kit InferencePool + WorkerPool."""
    from roboscope_kit.runtime.benchmark.queue import atomic_json, item_filename
    from roboscope_kit.runtime.benchmark.schema import WorkItem

    scratch_dir.mkdir(parents=True, exist_ok=True)
    reg = http_json(
        f"{base_url}/register",
        {
            "node_id": node_id,
            "gpu_device": gpu_device,
            "concurrency": concurrency,
            "replicas": replicas,
            "cpu_cores": cpu_cores,
            "host": socket.gethostname(),
        },
        auth_token=auth_token,
    )
    print(
        f"[{node_id}] registered roboscope ({backend.benchmark}/{backend.suite}) "
        f"gpu={gpu_device} K={concurrency} g={replicas} cpus={cpu_cores} "
        f"policy={reg.get('policy')} scratch={scratch_dir}",
        flush=True,
    )
    if reg.get("phase") == "complete":
        print(f"[{node_id}] coordinator already complete; exiting cleanly.", flush=True)
        close_http_pool_thread()
        return {"reported": 0, "pull_rpcs": 0, "complete_rpcs": 0}

    tel_ctrl: GPUTelemetryController | None = None
    if elastic_gpu:
        tel_ctrl = GPUTelemetryController(
            gpu_device=gpu_device,
            max_concurrency=concurrency,
            reserve_vram_gib=reserve_vram_gib,
            poll_interval_s=max(1.0, heartbeat_interval_s),
        )
        tel_ctrl.start()

    stop_hb = threading.Event()
    coord_complete = threading.Event()
    _start_heartbeat_thread(
        base_url=base_url,
        node_id=node_id,
        interval_s=heartbeat_interval_s,
        stop_event=stop_hb,
        coord_complete=coord_complete,
        auth_token=auth_token,
        telemetry_snapshot_fn=(tel_ctrl.telemetry_payload if tel_ctrl is not None else None),
    )

    handle = None
    pull_rpcs = 0
    complete_rpcs = 0
    reported_completed: set[str] = set()
    try:
        handle = backend.start_node_pool(
            gpu_device=gpu_device,
            concurrency=concurrency,
            replicas=replicas,
            base_port=base_port,
            policy_cmd=policy_cmd,
            policy_cwd=policy_cwd,
            scratch_dir=scratch_dir,
            ready_timeout_s=ready_timeout_s,
            eval_mode=eval_mode,
        )
        print(
            f"[{node_id}] policy ready in {handle.policy_load_s:.1f}s, "
            f"{concurrency} workers ready in {handle.worker_ready_s:.1f}s; waiting at barrier",
            flush=True,
        )
        while True:
            resp = http_json(
                f"{base_url}/ready", {"node_id": node_id}, auth_token=auth_token
            )
            if resp.get("phase") == "complete":
                coord_complete.set()
                break
            if resp.get("go"):
                break
            time.sleep(0.05)

        print(f"[{node_id}] barrier passed -> phase={resp.get('phase')}", flush=True)
        start_ts = time.monotonic()
        slowdown_logged = False
        local_seq = 0
        done_from_coord = coord_complete.is_set()
        queue = handle.queue

        while not coord_complete.is_set():
            handle.check_health()

            for comp_path in sorted(queue.completed_dir.glob("item-*.json")):
                if comp_path.name in reported_completed:
                    continue
                result_dict = json.loads(comp_path.read_text(encoding="utf-8"))
                try:
                    cresp = http_json(
                        f"{base_url}/complete",
                        {"node_id": node_id, "result": result_dict},
                        auth_token=auth_token,
                    )
                except urllib.error.URLError:
                    if coord_complete.is_set() or done_from_coord:
                        coord_complete.set()
                        break
                    raise
                reported_completed.add(comp_path.name)
                complete_rpcs += 1
                if cresp.get("phase") == "complete":
                    coord_complete.set()
                    break
            if coord_complete.is_set():
                break

            n_pending = _count_files(queue.pending_dir, "item-*.json")
            n_running = _count_files(queue.running_dir, "worker-*-item-*.json")
            inflight = n_pending + n_running

            eff_target = concurrency
            if tel_ctrl is not None:
                eff_target = min(eff_target, tel_ctrl.effective_target_concurrency())
            if (
                slowdown_after_s is not None
                and slowdown_concurrency is not None
                and (time.monotonic() - start_ts) >= slowdown_after_s
            ):
                eff_target = max(1, min(eff_target, slowdown_concurrency))
                if not slowdown_logged:
                    print(
                        f"[{node_id}] runtime slowdown active at t={time.monotonic()-start_ts:.1f}s: "
                        f"effective concurrency {concurrency} -> {eff_target}",
                        flush=True,
                    )
                    slowdown_logged = True

            if not done_from_coord:
                need = eff_target - inflight
                if need > 0:
                    try:
                        resp = http_json(
                            f"{base_url}/pull",
                            {"node_id": node_id, "want": need},
                            auth_token=auth_token,
                        )
                    except urllib.error.URLError:
                        if coord_complete.is_set():
                            break
                        raise
                    pull_rpcs += 1
                    action = resp.get("action")
                    if resp.get("phase") == "complete":
                        coord_complete.set()
                        break
                    if action == "assign":
                        for raw_item in resp.get("items", []):
                            local_item = WorkItem(
                                ordinal=local_seq,
                                item_id=raw_item["item_id"],
                                group_id=raw_item["group_id"],
                                payload=raw_item["payload"],
                                expected_results=int(raw_item["expected_results"]),
                            )
                            local_seq += 1
                            atomic_json(
                                queue.pending_dir / item_filename(local_item),
                                local_item.to_dict(),
                            )
                    elif action == "done":
                        done_from_coord = True
                    elif action == "wait":
                        time.sleep(0.01)

            if done_from_coord and queue.is_drained():
                for comp_path in sorted(queue.completed_dir.glob("item-*.json")):
                    if comp_path.name in reported_completed:
                        continue
                    result_dict = json.loads(comp_path.read_text(encoding="utf-8"))
                    try:
                        http_json(
                            f"{base_url}/complete",
                            {"node_id": node_id, "result": result_dict},
                            auth_token=auth_token,
                        )
                    except urllib.error.URLError:
                        break
                    reported_completed.add(comp_path.name)
                    complete_rpcs += 1
                break

            time.sleep(poll_interval_s)
    finally:
        stop_hb.set()
        if tel_ctrl is not None:
            tel_ctrl.stop()
        if handle is not None:
            handle.stop()
        close_http_pool_thread()

    print(
        f"[{node_id}] finished cleanly: reported={len(reported_completed)} "
        f"pull_rpcs={pull_rpcs} complete_rpcs={complete_rpcs}",
        flush=True,
    )
    return {
        "reported": len(reported_completed),
        "pull_rpcs": pull_rpcs,
        "complete_rpcs": complete_rpcs,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robosched agent",
        description="Run a standalone RoboSched NodeAgent connecting to a Coordinator.",
    )
    parser.add_argument("--node-id", required=True)
    parser.add_argument("--coordinator-url", required=True)
    parser.add_argument(
        "--backend",
        choices=("roboscope", "python", "cmd", "persistent-cmd"),
        default="roboscope",
    )
    parser.add_argument("--python-backend", default=None)
    parser.add_argument("--backend-config-json", default="{}")
    parser.add_argument("--cmd", default=None, help="Shell command template for cmd / persistent-cmd")
    parser.add_argument("--cmd-cwd", type=Path, default=None)
    parser.add_argument("--cmd-timeout-s", type=float, default=None)
    parser.add_argument("--gpu-device", required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--base-port", type=int, default=17200)
    parser.add_argument("--benchmark", default="libero")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--tasks", default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--runtime", type=Path, default=None)
    parser.add_argument("--policy-cmd", default=None)
    parser.add_argument("--policy-cwd", type=Path, default=Path("."))
    parser.add_argument("--local-scratch", type=Path, required=True)
    parser.add_argument("--cpu-set", default=None)
    parser.add_argument("--poll-interval-s", type=float, default=0.015)
    parser.add_argument("--heartbeat-interval-s", type=float, default=2.0)
    parser.add_argument("--ready-timeout-s", type=float, default=600.0)
    parser.add_argument("--eval-mode", choices=("strict", "fast"), default="fast")
    parser.add_argument("--auth-token", default=None)
    parser.add_argument("--slowdown-after-s", type=float, default=None)
    parser.add_argument("--slowdown-concurrency", type=int, default=None)
    parser.add_argument("--elastic-gpu", action="store_true")
    parser.add_argument("--reserve-vram-gib", type=float, default=4.0)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    def _handle_sigterm(signum: int, frame: Any) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    cpu_cores: int | None = None
    if args.cpu_set and hasattr(os, "sched_setaffinity"):
        cpus = _parse_cpu_list(args.cpu_set)
        os.sched_setaffinity(0, cpus)
        cpu_cores = len(cpus)

    base_url = args.coordinator_url.rstrip("/")

    if args.backend in ("python", "cmd", "persistent-cmd"):
        if args.backend == "python":
            if not args.python_backend:
                raise ValueError("--python-backend is required for --backend python")
            backend: EvalBackend = load_python_backend(
                args.python_backend, json.loads(args.backend_config_json)
            )
        elif args.backend == "persistent-cmd":
            if not args.cmd:
                raise ValueError("--cmd is required for --backend persistent-cmd")
            backend = PersistentCommandBackend(
                cmd_template=args.cmd,
                items=[],
                cwd=args.cmd_cwd,
                timeout_s=args.cmd_timeout_s,
                benchmark=args.benchmark if args.benchmark != "libero" else "persistent-cmd",
                suite=args.suite if args.suite != "libero_10" else "default",
            )
        else:
            if not args.cmd:
                raise ValueError("--cmd is required for --backend cmd")
            backend = CommandBackend(
                cmd_template=args.cmd,
                items=[],
                cwd=args.cmd_cwd,
                timeout_s=args.cmd_timeout_s,
                benchmark=args.benchmark if args.benchmark != "libero" else "cmd",
                suite=args.suite if args.suite != "libero_10" else "default",
            )
        run_python_agent(
            backend=backend,
            node_id=args.node_id,
            base_url=base_url,
            gpu_device=args.gpu_device,
            concurrency=args.concurrency,
            replicas=args.replicas,
            cpu_cores=cpu_cores,
            scratch_dir=args.local_scratch,
            poll_interval_s=args.poll_interval_s,
            heartbeat_interval_s=args.heartbeat_interval_s,
            auth_token=args.auth_token,
            slowdown_after_s=args.slowdown_after_s,
            slowdown_concurrency=args.slowdown_concurrency,
            elastic_gpu=args.elastic_gpu,
            reserve_vram_gib=args.reserve_vram_gib,
        )
    else:
        if args.runtime is None or args.checkpoint is None or not args.policy_cmd:
            raise ValueError("--runtime, --checkpoint, and --policy-cmd are required for roboscope backend")
        backend = RoboScopeBackend(
            benchmark=args.benchmark,
            suite=args.suite,
            runtime_dir=args.runtime,
            episodes=args.episodes,
            tasks=args.tasks,
            checkpoint_path=args.checkpoint,
            output_dir=args.local_scratch,
        )
        run_roboscope_agent(
            backend=backend,
            node_id=args.node_id,
            base_url=base_url,
            gpu_device=args.gpu_device,
            concurrency=args.concurrency,
            replicas=args.replicas,
            base_port=args.base_port,
            policy_cmd=args.policy_cmd,
            policy_cwd=args.policy_cwd,
            scratch_dir=args.local_scratch,
            cpu_cores=cpu_cores,
            poll_interval_s=args.poll_interval_s,
            heartbeat_interval_s=args.heartbeat_interval_s,
            ready_timeout_s=args.ready_timeout_s,
            eval_mode=args.eval_mode,
            auth_token=args.auth_token,
            slowdown_after_s=args.slowdown_after_s,
            slowdown_concurrency=args.slowdown_concurrency,
            elastic_gpu=args.elastic_gpu,
            reserve_vram_gib=args.reserve_vram_gib,
        )


if __name__ == "__main__":
    main()
