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
from robosched.backends.vecenv import VecEnvEvalBackend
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
    on_cancel_items_fn: Callable[[list[str]], None] | None = None,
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
                    if on_cancel_items_fn is not None and resp.get("cancel_items"):
                        on_cancel_items_fn([str(x) for x in resp["cancel_items"]])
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
    init_ck = str(
        reg.get("initial_checkpoint")
        or (
            (reg.get("checkpoints") or ["default"])[0]
            if isinstance(reg.get("checkpoints"), list) and reg.get("checkpoints")
            else "default"
        )
    )
    init_ck_path = reg.get("initial_checkpoint_path")
    active_ck_box = [init_ck]

    def _on_progress(item_id: str, step: int, max_steps: int | None) -> None:
        with progress_lock:
            inflight_progress[item_id] = [int(step), max_steps]

    def _progress_snapshot() -> dict[str, list[Any]]:
        with progress_lock:
            return dict(inflight_progress)

    def _on_cancel_items(item_ids: list[str]) -> None:
        for cid in item_ids:
            try:
                backend.cancel_item(cid)
            except Exception:
                pass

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
        on_cancel_items_fn=_on_cancel_items,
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
        if init_ck_path:
            backend.switch_checkpoint(init_ck, str(init_ck_path))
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
                        if resp.get("cancel_items"):
                            _on_cancel_items([str(x) for x in resp["cancel_items"]])
                        action = resp.get("action")
                        if resp.get("phase") == "complete":
                            coord_complete.set()
                            break
                        if action == "assign":
                            sw = resp.get("switch_checkpoint")
                            if isinstance(sw, dict) and sw.get("checkpoint_id"):
                                new_ck = str(sw["checkpoint_id"])
                                active_ck_box[0] = new_ck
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
                                backend.switch_checkpoint(new_ck, sw.get("checkpoint_path"))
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


def run_vecenv_agent(
    *,
    backend: VecEnvEvalBackend,
    node_id: str,
    base_url: str,
    gpu_device: str,
    concurrency: int,
    replicas: int,
    cpu_cores: int | None,
    scratch_dir: Path,
    heartbeat_interval_s: float = 2.0,
    auth_token: str | None = None,
    slowdown_after_s: float | None = None,
    slowdown_concurrency: int | None = None,
    elastic_gpu: bool = False,
    reserve_vram_gib: float = 4.0,
    telemetry_controller: GPUTelemetryController | None = None,
) -> dict[str, int]:
    """Run a NodeAgent backed by `AutoRefillVecEnvRunner` (`--backend vecenv`)."""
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
    if reg.get("phase") == "complete":
        close_http_pool_thread()
        return {"reported": 0, "pull_rpcs": 0, "complete_rpcs": 0}

    progress_lock = threading.Lock()
    inflight_progress: dict[str, list[Any]] = {}
    cancelled_lock = threading.Lock()
    cancelled_ids: set[str] = set()
    init_ck = str(
        reg.get("initial_checkpoint")
        or (
            (reg.get("checkpoints") or ["default"])[0]
            if isinstance(reg.get("checkpoints"), list) and reg.get("checkpoints")
            else "default"
        )
    )
    init_ck_path = reg.get("initial_checkpoint_path")
    active_ck_box = [init_ck]

    def _on_progress_map(pmap: dict[str, tuple[int, int | None]]) -> None:
        with progress_lock:
            inflight_progress.clear()
            for iid, (st, ms) in pmap.items():
                inflight_progress[iid] = [int(st), ms]

    def _progress_snapshot() -> dict[str, list[Any]]:
        with progress_lock:
            return dict(inflight_progress)

    def _on_cancel_items(item_ids: list[str]) -> None:
        with cancelled_lock:
            cancelled_ids.update(item_ids)

    def _is_cancelled(item_id: str) -> bool:
        with cancelled_lock:
            return item_id in cancelled_ids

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
        on_cancel_items_fn=_on_cancel_items,
    )

    stats = {"reported": 0, "pull_rpcs": 0, "complete_rpcs": 0}
    node_setup_done = False
    try:
        backend.setup_node(
            gpu_device=gpu_device,
            concurrency=concurrency,
            scratch_dir=scratch_dir,
        )
        node_setup_done = True
        if init_ck_path:
            backend.switch_checkpoint(init_ck, str(init_ck_path))
        while True:
            resp = http_json(f"{base_url}/ready", {"node_id": node_id}, auth_token=auth_token)
            if resp.get("phase") == "complete":
                coord_complete.set()
                return stats
            if resp.get("go"):
                break
            time.sleep(0.05)

        start_ts = time.monotonic()
        done_from_coord = [coord_complete.is_set()]

        def _pull_items(want: int) -> list[WorkItemSpec]:
            if coord_complete.is_set() or done_from_coord[0]:
                return []
            try:
                resp = http_json(
                    f"{base_url}/pull",
                    {"node_id": node_id, "want": want},
                    auth_token=auth_token,
                )
            except urllib.error.URLError:
                coord_complete.set()
                done_from_coord[0] = True
                return []
            stats["pull_rpcs"] += 1
            if resp.get("cancel_items"):
                _on_cancel_items([str(x) for x in resp["cancel_items"]])
            if resp.get("phase") == "complete":
                coord_complete.set()
                done_from_coord[0] = True
                return []
            if resp.get("action") == "done":
                done_from_coord[0] = True
                return []
            if resp.get("action") == "assign":
                sw = resp.get("switch_checkpoint")
                if isinstance(sw, dict) and sw.get("checkpoint_id"):
                    new_ck = str(sw["checkpoint_id"])
                    backend.switch_checkpoint(new_ck, sw.get("checkpoint_path"))
                    active_ck_box[0] = new_ck
                return [WorkItemSpec.from_dict(it) for it in resp.get("items", [])]
            return []

        def _has_more_work() -> bool:
            return not (coord_complete.is_set() or done_from_coord[0])

        def _report_complete(result_dict: dict[str, Any]) -> None:
            try:
                cresp = http_json(
                    f"{base_url}/complete",
                    {"node_id": node_id, "result": result_dict},
                    auth_token=auth_token,
                )
            except urllib.error.URLError:
                coord_complete.set()
                return
            stats["reported"] += 1
            stats["complete_rpcs"] += 1
            if cresp.get("phase") == "complete":
                coord_complete.set()

        def _effective_slots() -> int:
            eff_k = concurrency
            if tel_ctrl is not None:
                eff_k = min(eff_k, tel_ctrl.effective_target_concurrency())
            if (
                slowdown_after_s is not None
                and slowdown_concurrency is not None
                and (time.monotonic() - start_ts) >= slowdown_after_s
            ):
                eff_k = max(1, min(eff_k, slowdown_concurrency))
            return eff_k

        runner = backend.create_runner(
            pull_items_fn=_pull_items,
            report_complete_fn=_report_complete,
            progress_fn=_on_progress_map,
            effective_slots_fn=_effective_slots,
            is_cancelled_fn=_is_cancelled,
            has_more_work_fn=_has_more_work,
        )
        run_info = runner.run_until_drained()
        print(
            f"[{node_id}] vecenv finished: ep={run_info['completed_episodes']} "
            f"util={run_info['slot_utilization']*100:.1f}% steps/s={run_info['steps_per_s']}",
            flush=True,
        )
    finally:
        stop_hb.set()
        if tel_ctrl is not None:
            tel_ctrl.stop()
        if node_setup_done:
            backend.teardown_node()
        close_http_pool_thread()
    return stats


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

    init_ck = str(
        reg.get("initial_checkpoint")
        or (
            (reg.get("checkpoints") or ["default"])[0]
            if isinstance(reg.get("checkpoints"), list) and reg.get("checkpoints")
            else "default"
        )
    )
    init_ck_path = reg.get("initial_checkpoint_path")
    if init_ck_path and Path(str(init_ck_path)).exists():
        backend.checkpoint_path = Path(str(init_ck_path))
    active_ck_box = [init_ck]
    state_dir = scratch_dir / "worker-state"

    def _roboscope_progress_snapshot() -> dict[str, list[Any]]:
        snap: dict[str, list[Any]] = {}
        if not state_dir.is_dir():
            return snap
        for sp in state_dir.glob("worker-*.json"):
            try:
                data = json.loads(sp.read_text(encoding="utf-8"))
                iid = data.get("item_id") or data.get("active_item_id")
                step = data.get("step") or data.get("current_step")
                if iid and step is not None and int(step) > 0:
                    max_s = data.get("max_steps")
                    snap[str(iid)] = [int(step), int(max_s) if max_s is not None else None]
            except Exception:
                continue
        return snap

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
        progress_snapshot_fn=_roboscope_progress_snapshot,
        telemetry_snapshot_fn=(tel_ctrl.telemetry_payload if tel_ctrl is not None else None),
        active_checkpoint_fn=lambda: active_ck_box[0],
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
                        sw = resp.get("switch_checkpoint")
                        if isinstance(sw, dict) and sw.get("checkpoint_id"):
                            new_ck = str(sw["checkpoint_id"])
                            active_ck_box[0] = new_ck
                            # Drain any currently pending/running items from the previous checkpoint
                            # before hot-swapping InferencePool weights (simulator workers stay warm!).
                            while not queue.is_drained():
                                handle.check_health()
                                for comp_path in sorted(queue.completed_dir.glob("item-*.json")):
                                    if comp_path.name in reported_completed:
                                        continue
                                    res_old = json.loads(comp_path.read_text(encoding="utf-8"))
                                    cresp_old = http_json(
                                        f"{base_url}/complete",
                                        {"node_id": node_id, "result": res_old},
                                        auth_token=auth_token,
                                    )
                                    reported_completed.add(comp_path.name)
                                    complete_rpcs += 1
                                    if cresp_old.get("phase") == "complete":
                                        coord_complete.set()
                                        break
                                if coord_complete.is_set():
                                    break
                                time.sleep(poll_interval_s)
                            if coord_complete.is_set():
                                break
                            new_ck_path = sw.get("checkpoint_path")
                            if new_ck_path:
                                dt_sw = handle.switch_checkpoint(Path(str(new_ck_path)))
                                print(
                                    f"[{node_id}] hot-swapped InferencePool -> {new_ck} "
                                    f"in {dt_sw:.1f}s (sim workers kept warm!)",
                                    flush=True,
                                )

                        for raw_item in resp.get("items", []):
                            payload_copy = dict(raw_item["payload"])
                            if raw_item.get("policy_seed") is not None:
                                payload_copy.setdefault("policy_seed", int(raw_item["policy_seed"]))
                            if raw_item.get("checkpoint_id"):
                                payload_copy.setdefault("checkpoint_id", str(raw_item["checkpoint_id"]))
                            local_item = WorkItem(
                                ordinal=local_seq,
                                item_id=raw_item["item_id"],
                                group_id=raw_item["group_id"],
                                payload=payload_copy,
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
        choices=("roboscope", "python", "cmd", "persistent-cmd", "vecenv", "openpi"),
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

    if args.backend == "vecenv":
        if not args.python_backend:
            raise ValueError("--python-backend is required for --backend vecenv")
        vbackend = load_python_backend(
            args.python_backend, json.loads(args.backend_config_json)
        )
        if not isinstance(vbackend, VecEnvEvalBackend):
            raise TypeError(
                f"--backend vecenv requires a VecEnvEvalBackend factory, got {type(vbackend)!r}"
            )
        run_vecenv_agent(
            backend=vbackend,
            node_id=args.node_id,
            base_url=base_url,
            gpu_device=args.gpu_device,
            concurrency=args.concurrency,
            replicas=args.replicas,
            cpu_cores=cpu_cores,
            scratch_dir=args.local_scratch,
            heartbeat_interval_s=args.heartbeat_interval_s,
            auth_token=args.auth_token,
            slowdown_after_s=args.slowdown_after_s,
            slowdown_concurrency=args.slowdown_concurrency,
            elastic_gpu=args.elastic_gpu,
            reserve_vram_gib=args.reserve_vram_gib,
        )
    elif args.backend in ("python", "cmd", "persistent-cmd", "openpi"):
        if args.backend in ("python", "openpi"):
            if not args.python_backend:
                raise ValueError(f"--python-backend is required for --backend {args.backend}")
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
