"""Unified local multi-GPU & multi-host SSH launcher with live progress reporting."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from robosched import profiling
from robosched.runtime.autosizer import auto_plan_local_nodes
from robosched.runtime.transport import SSHTunnel, find_free_port_block, http_json


def _dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def checkpoint_stamp(src: Path) -> str:
    """Metadata change detector. Pass --protocol-id for immutable weight identity."""
    src = src.resolve()
    digest = hashlib.sha256(str(src).encode())
    if src.exists():
        files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())
        for p in files:
            stat = p.stat()
            digest.update(json.dumps([str(p.relative_to(src)),stat.st_size,stat.st_mtime_ns]).encode())
    return digest.hexdigest()


def stage_checkpoint_to_shm(
    src: Path,
    *,
    shm_root: Path = Path("/dev/shm/robosched_ckpt_cache"),
    min_free_after_gib: float = 16.0,
) -> Path:
    """Stage a checkpoint directory once into `/dev/shm` for fast multi-GPU parallel load.

    Reuses an existing `.ready`-marked cache across runs (0s staging on warm hits).
    Falls back cleanly to `src` if `/dev/shm` lacks safe RAM headroom.
    """
    src = Path(src).resolve()
    if not Path("/dev/shm").is_dir() or not src.exists():
        return src
    tag = f"{src.name}_{checkpoint_stamp(src)[:24]}"
    dst = shm_root / tag
    ready_marker = shm_root / f".{tag}.ready"
    if ready_marker.is_file() and dst.exists():
        print(f"[robosched] reusing /dev/shm cached checkpoint: {dst}", flush=True)
        return dst

    size_bytes = _dir_size_bytes(src)
    free_bytes = shutil.disk_usage("/dev/shm").free
    need_bytes = size_bytes + int(min_free_after_gib * (1024**3))
    if free_bytes < need_bytes:
        print(
            f"[robosched] skipping /dev/shm stage: need {need_bytes / (1024**3):.1f} GiB, "
            f"free {free_bytes / (1024**3):.1f} GiB",
            flush=True,
        )
        return src

    shm_root.mkdir(parents=True, exist_ok=True)
    tmp_dst = shm_root / f".tmp_{tag}_{os.getpid()}"
    t0 = time.monotonic()
    print(
        f"[robosched] staging {size_bytes / (1024**3):.2f} GiB checkpoint to {dst} (one-time)...",
        flush=True,
    )
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst) if tmp_dst.is_dir() else tmp_dst.unlink()
    if src.is_dir():
        shutil.copytree(src, tmp_dst, symlinks=True)
    else:
        shutil.copy2(src, tmp_dst)
    if dst.exists():
        shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
    tmp_dst.rename(dst)
    ready_marker.write_text(f"{src}\n", encoding="utf-8")
    print(f"[robosched] staged checkpoint to /dev/shm in {time.monotonic() - t0:.1f}s", flush=True)
    return dst


def stage_checkpoints_map_to_shm(
    checkpoints_map: dict[str, str],
    *,
    num_sync_initial: int = 1,
    shm_root: Path = Path("/dev/shm/robosched_ckpt_cache"),
    min_free_after_gib: float = 16.0,
) -> tuple[dict[str, str], threading.Thread | None]:
    """Stage multi-checkpoint sweep files into `/dev/shm` with async prefetch & safe headroom.

    Stages the first `num_sync_initial` checkpoints synchronously (so GPUs booting immediately
    hit `/dev/shm` at 0s latency), then prefetches remaining checkpoints in a background thread
    when safe RAM headroom exists.
    """
    if not checkpoints_map or not Path("/dev/shm").is_dir():
        return dict(checkpoints_map), None

    items = list(checkpoints_map.items())
    staged_map: dict[str, str] = {}
    k_sync = max(1, min(len(items), int(num_sync_initial)))
    for ck_id, ck_path in items[:k_sync]:
        staged_map[ck_id] = str(
            stage_checkpoint_to_shm(
                Path(ck_path), shm_root=shm_root, min_free_after_gib=min_free_after_gib
            )
        )

    rest = items[k_sync:]
    if not rest:
        return staged_map, None

    # Pre-check whether each remaining checkpoint already has a warm ready marker; if not,
    # keep original path in map (always safe if accessed early) while prefetching asynchronously.
    to_prefetch: list[tuple[str, Path]] = []
    for ck_id, ck_path in rest:
        src = Path(ck_path).resolve()
        if src.exists():
            tag = f"{src.name}_{checkpoint_stamp(src)[:24]}"
            dst = shm_root / tag
            ready_marker = shm_root / f".{tag}.ready"
            if ready_marker.is_file() and dst.exists():
                staged_map[ck_id] = str(dst)
                continue
            to_prefetch.append((ck_id, src))
        staged_map[ck_id] = ck_path

    if not to_prefetch:
        return staged_map, None

    def _prefetch_bg() -> None:
        for _ck_id, src in to_prefetch:
            try:
                stage_checkpoint_to_shm(
                    src, shm_root=shm_root, min_free_after_gib=min_free_after_gib
                )
            except Exception:
                pass

    th = threading.Thread(target=_prefetch_bg, daemon=True)
    th.start()
    return staged_map, th


def _signal_exit(proc: subprocess.Popen, event: threading.Event) -> None:
    proc.wait()
    event.set()


def parse_node_spec(spec: str) -> dict[str, Any]:
    """Parse `node_id:gpu:K:g[:cpuset]` OR `ssh://host/node_id:gpu:K:g[:cpuset]`."""
    ssh_host: str | None = None
    body = spec
    if spec.startswith("ssh://"):
        rest = spec[len("ssh://") :]
        if "/" not in rest:
            raise ValueError(f"invalid ssh node spec {spec!r}; expected ssh://host/node_id:gpu:K:g[:cpuset]")
        ssh_host, body = rest.split("/", 1)
    parts = body.split(":")
    if len(parts) < 4:
        raise ValueError(f"invalid --node spec {spec!r}; expected node_id:gpu:K:g[:cpuset]")
    return {
        "ssh_host": ssh_host,
        "node_id": parts[0],
        "gpu_device": parts[1],
        "concurrency": int(parts[2]),
        "replicas": int(parts[3]),
        "cpu_set": parts[4] if len(parts) >= 5 and parts[4] else None,
    }


def parse_slowdown_spec(spec: str) -> tuple[str, float, int]:
    """Parse `node_id:after_s:target_concurrency` e.g. `node0:35:1`."""
    parts = spec.split(":")
    if len(parts) != 3:
        raise ValueError(f"invalid --slowdown spec {spec!r}; expected node_id:after_s:target_K")
    return parts[0], float(parts[1]), int(parts[2])


def resolve_nodes(
    *,
    node_specs: list[str] | None,
    gpus: str | None,
    max_gpus: int,
    model_vram_gib: float,
    reserve_vram_gib: float,
) -> list[dict[str, Any]]:
    if node_specs:
        return [parse_node_spec(s) for s in node_specs]
    if gpus is None or gpus.strip().lower() == "auto":
        return auto_plan_local_nodes(
            max_gpus=max_gpus,
            model_vram_gib=model_vram_gib,
            reserve_vram_gib=reserve_vram_gib,
        )
    gpu_ids = [g.strip() for g in gpus.split(",") if g.strip()]
    return auto_plan_local_nodes(
        gpu_ids=gpu_ids,
        max_gpus=len(gpu_ids),
        model_vram_gib=model_vram_gib,
        reserve_vram_gib=reserve_vram_gib,
    )


def _libero_env(env: dict[str, str]) -> dict[str, str]:
    """Forward only explicitly selected Kit transport / native simulator flags."""
    keys = (
        "ROBOSCOPE_POLICY_ENCODING",
        "ROBOSCHED_REPLICA_START_PEAK_GIB",
        "ROBOSCHED_LIBERO_CHUNK_CAMERA",
        "ROBOSCHED_LIBERO_RGB",
        "ROBOSCHED_LIBERO_SESSION",
        "ROBOSCHED_LIBERO_EGL_MATCH",
        "ROBOSCHED_LIBERO_PRELOAD",
        "ROBOSCHED_LIBERO_RESEED",
        "ROBOSCHED_LIBERO_PROFILE",
        "ROBOSCHED_LIBERO_AUDIT",
        "ROBOSCHED_LIBERO_MJCF_CACHE",
        "ROBOSCHED_LIBERO_MJCF_CACHE_SIZE",
        "ROBOSCHED_LIBERO_REUSE_MODEL",
        "ROBOSCHED_LIBERO_CLEAN_SOFT_RESET",
    )
    return {key: env[key] for key in keys if key in env}


def run_distributed(
    *,
    policy: str,
    backend: str,
    output_dir: Path,
    nodes: list[dict[str, Any]],
    python_exec: str | None = None,
    remote_python_exec: str | None = None,
    extra_pythonpath: list[str] | None = None,
    # Backend params (roboscope)
    benchmark: str | None = None,
    suite: str | None = None,
    episodes: int = 10,
    tasks: str | None = None,
    runtime_dir: Path | None = None,
    checkpoint: Path | None = None,
    policy_cmd: str | None = None,
    policy_cwd: Path | None = None,
    eval_mode: str = "fast",
    # Backend params (python)
    python_backend: str | None = None,
    backend_config_json: str = "{}",
    # Backend params (cmd)
    cmd_template: str | None = None,
    items_jsonl: Path | None = None,
    cmd_cwd: Path | None = None,
    cmd_timeout_s: float | None = None,
    # Scheduler params
    port: int = 0,
    pilot_episodes_per_task: int = 1,
    pilot_mode: str = "streaming",
    start_mode: str = "barrier",
    cost_cache: Path | None = None,
    min_steal_gain_s: float = 0.5,
    locality_block_size: int = 2,
    affinity_tail: str = "split",
    rebalance_interval_s: float = 15.0,
    speculative_tail: bool = False,
    speculative_mode: str | None = None,
    budget_mode: str = "exact",
    selection_only: bool = False,
    max_flips: int = 0,
    savi_seed: int | None = None,
    protocol_id: str = "",
    savi_alpha: float = 0.05,
    savi_top_k: int = 1,
    savi_min_rounds: int = 4,
    savi_target_half_width: float | None = None,
    checkpoints_map: dict[str, str] | None = None,
    elastic_gpu: bool = False,
    tune_concurrency: bool = False,
    reserve_vram_gib: float = 4.0,
    stage_checkpoint_shm: bool = False,
    lease_timeout_s: float = 60.0,
    heartbeat_interval_s: float = 2.0,
    resume: bool = False,
    local_scratch_root: Path | None = None,
    slowdowns: dict[str, tuple[float, int]] | None = None,
    allow_node_crash: bool = False,
    status_interval_s: float = 10.0,
    profile: bool = False,
) -> dict[str, Any]:
    """Launch Coordinator + local/SSH NodeAgents, monitor live status, return summary."""
    # Omission and an explicitly selected LIBERO-Long evaluation are different.
    benchmark = benchmark or ("libero" if backend == "roboscope" else backend)
    suite = suite or ("libero_10" if backend == "roboscope" else "default")
    if affinity_tail != "split" and policy != "worker_affinity":
        raise ValueError("--affinity-tail other than split requires worker_affinity")
    if policy == "worker_affinity" and backend not in ("roboscope", "persistent-cmd"):
        raise ValueError("worker_affinity requires RoboScope Kit or persistent-cmd workers")
    started = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scratch_root = Path(local_scratch_root) if local_scratch_root else (output_dir / "nodes")
    py = python_exec or sys.executable
    remote_py = remote_python_exec or py
    auth_token = secrets.token_hex(12)

    if tune_concurrency and (backend != "roboscope" or checkpoints_map or budget_mode != "exact"
                             or speculative_tail or speculative_mode not in (None, "off", "failover_only")
                             or policy == "late_speculative" or lease_timeout_s <= 0):
        raise ValueError("--tune-concurrency requires single-checkpoint exact RoboScope with leases and races off")
    effective_checkpoint = checkpoint
    effective_checkpoints_map = dict(checkpoints_map) if checkpoints_map else None
    if stage_checkpoint_shm and all(not n.get("ssh_host") for n in nodes):
        if effective_checkpoints_map:
            n_sync = len(effective_checkpoints_map) if budget_mode != "exact" else 1
            effective_checkpoints_map, _ = stage_checkpoints_map_to_shm(
                effective_checkpoints_map, num_sync_initial=n_sync
            )
            first_key = next(iter(effective_checkpoints_map))
            effective_checkpoint = Path(effective_checkpoints_map[first_key])
        elif checkpoint is not None:
            effective_checkpoint = stage_checkpoint_to_shm(Path(checkpoint))

    env = os.environ.copy()
    pp_parts = list(extra_pythonpath or [])
    if env.get("PYTHONPATH"):
        pp_parts.append(env["PYTHONPATH"])
    if pp_parts:
        env["PYTHONPATH"] = ":".join(pp_parts)

    coord_cmd = [
        py,
        "-m", "robosched.runtime.coordinator_cli",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--policy", policy,
        "--backend", backend,
        "--expected-nodes", str(len(nodes)),
        "--output-dir", str(output_dir),
        "--pilot-episodes-per-task", str(pilot_episodes_per_task),
        "--pilot-mode", pilot_mode,
        "--start-mode", start_mode,
        "--min-steal-gain-s", str(min_steal_gain_s),
        "--locality-block-size", str(locality_block_size),
        "--affinity-tail", affinity_tail,
        "--rebalance-interval-s", str(rebalance_interval_s),
        "--lease-timeout-s", str(lease_timeout_s),
        "--auth-token", auth_token,
    ]
    if speculative_tail:
        coord_cmd.append("--speculative-tail")
    if speculative_mode:
        coord_cmd += ["--speculative-mode", str(speculative_mode)]
    coord_cmd += [
        "--budget-mode", str(budget_mode),
        "--savi-alpha", str(savi_alpha),
        "--savi-top-k", str(savi_top_k),
        "--savi-min-rounds", str(savi_min_rounds),
    ]
    protocol = [backend, str(checkpoint), checkpoints_map, eval_mode, policy_cmd, str(policy_cwd),
                python_backend, backend_config_json, cmd_template, str(cmd_cwd), protocol_id, tune_concurrency]
    paths = list((checkpoints_map or {}).values()) or ([str(checkpoint)] if checkpoint else [])
    protocol.append([checkpoint_stamp(Path(p)) for p in paths])
    libero_env = _libero_env(env) if backend == "roboscope" and benchmark == "libero" else {}
    if backend == "roboscope" and benchmark == "libero" and (
        policy == "worker_affinity" or libero_env.get("ROBOSCHED_LIBERO_RESEED") == "1"
    ):
        protocol.append("libero-fresh-reset-seed-properties-v2")
    if libero_env.get("ROBOSCHED_LIBERO_MJCF_CACHE") == "1":
        if eval_mode != "fast" or libero_env.get("ROBOSCHED_LIBERO_REUSE_MODEL") == "1":
            raise ValueError("LIBERO MJCF cache requires fast mode and hard resets")
        protocol.append("libero-mjcf-copy-v1")
    if libero_env.get("ROBOSCHED_LIBERO_REUSE_MODEL") == "1" and eval_mode == "fast":
        # Never resume a hard-reset WAL into a run with different reset semantics.
        protocol.append("libero-soft-reset-v1")
    if libero_env.get("ROBOSCHED_LIBERO_CLEAN_SOFT_RESET") == "1":
        protocol.append("libero-clean-preplacement-reset-v3")
    if libero_env.get("ROBOSCHED_LIBERO_AUDIT") == "1":
        protocol.append("libero-mjstate-integration-v1")
    coord_cmd += ["--protocol-id", hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()]
    coord_cmd += ["--max-flips", str(max_flips)]
    if selection_only:
        coord_cmd += ["--selection-only"]
    if savi_seed is not None:
        coord_cmd += ["--savi-seed", str(savi_seed)]
    if savi_target_half_width is not None:
        coord_cmd += ["--savi-target-half-width", str(savi_target_half_width)]
    if effective_checkpoints_map:
        coord_cmd += ["--checkpoints-json", json.dumps(effective_checkpoints_map)]
    if backend == "roboscope":
        coord_cmd += [
            "--benchmark", benchmark,
            "--suite", suite,
            "--episodes", str(episodes),
            "--runtime", str(runtime_dir),
        ]
        if tasks:
            coord_cmd += ["--tasks", tasks]
    elif backend in ("cmd", "persistent-cmd"):
        if not cmd_template:
            raise ValueError(f"--cmd is required for --backend {backend}")
        coord_cmd += [
            "--cmd", cmd_template,
            "--benchmark", benchmark,
            "--suite", suite,
            "--episodes", str(episodes),
        ]
        if items_jsonl:
            coord_cmd += ["--items-jsonl", str(items_jsonl)]
        if tasks:
            coord_cmd += ["--tasks", tasks]
        if cmd_cwd:
            coord_cmd += ["--cmd-cwd", str(cmd_cwd)]
        if cmd_timeout_s is not None:
            coord_cmd += ["--cmd-timeout-s", str(cmd_timeout_s)]
    else:
        coord_cmd += [
            "--python-backend", str(python_backend),
            "--backend-config-json", backend_config_json,
        ]
    if cost_cache:
        coord_cmd += ["--cost-cache", str(cost_cache)]
    if profile:
        coord_cmd += ["--profile"]
    if resume:
        coord_cmd += ["--resume"]

    ready_file = output_dir / "coordinator.ready"
    if ready_file.exists():
        ready_file.unlink()

    coord_log = (output_dir / "coordinator.log").open("w", encoding="utf-8")
    coord_proc = subprocess.Popen(coord_cmd, env=env, stdout=coord_log, stderr=subprocess.STDOUT)

    deadline = time.monotonic() + 30.0
    poll_s = 0.004
    while time.monotonic() < deadline:
        if ready_file.is_file():
            break
        if coord_proc.poll() is not None:
            coord_log.close()
            raise RuntimeError(
                f"Coordinator failed early (rc={coord_proc.returncode}); see {output_dir / 'coordinator.log'}"
            )
        time.sleep(poll_s)
        poll_s = min(0.10, poll_s * 1.3)
    else:
        coord_proc.terminate()
        coord_proc.wait(timeout=5)
        coord_log.close()
        raise TimeoutError("Coordinator did not write coordinator.ready within 30s")

    ready_at = time.perf_counter()
    actual_port = int(json.loads(ready_file.read_text(encoding="utf-8"))["port"])
    local_coord_url = f"http://127.0.0.1:{actual_port}"

    def notify_workers_exited() -> None:
        # Failure to deliver this optional notice falls back to the normal grace period.
        try:
            http_json(f"{local_coord_url}/workers_exited", {}, auth_token=auth_token, timeout_s=1.0)
        except OSError:
            pass

    # Fast-path: if `--resume` already recovered 100% of items from WAL, skip launching agents.
    try:
        health = http_json(f"{local_coord_url}/health", auth_token=auth_token, timeout_s=5.0)
    except Exception:
        health = {}
    if health.get("phase") == "complete":
        notify_workers_exited()
        coord_proc.wait(timeout=15.0)
        coord_log.close()
        if profile:
            profiling.collect(output_dir, [], started, ready_at)
        summary_path = output_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        print(
            f"=== COMPLETED (resumed 100% from WAL): {policy} -> {output_dir} ===\n"
            f"resumed={summary.get('resumed_items', 0)}/{summary.get('total_episodes', 0)}  "
            f"SR={summary.get('success_rate', 0.0)*100:.1f}%  "
            f"verified={summary.get('integrity', {}).get('coverage_verified', False)}",
            flush=True,
        )
        return summary

    reserved_ports: set[int] = {actual_port}
    node_procs: list[tuple[str, subprocess.Popen[Any]]] = []
    node_logs: list[Any] = []
    tunnels: list[SSHTunnel] = []
    slowdowns = slowdowns or {}

    try:
        for idx, n in enumerate(nodes):
            nid = n["node_id"]
            n_scratch = scratch_root / nid
            block_size = max(4, int(n["replicas"]) + 2)
            base_port = find_free_port_block(
                block_size, start=17200 + idx * 40, used=reserved_ports
            )
            for k in range(block_size):
                reserved_ports.add(base_port + k)

            agent_coord_url = local_coord_url
            ssh_host = n.get("ssh_host")
            if ssh_host:
                remote_port = 19300 + idx
                tunnel = SSHTunnel(
                    ssh_host=ssh_host,
                    local_port=actual_port,
                    remote_port=remote_port,
                )
                agent_coord_url = tunnel.start()
                tunnels.append(tunnel)

            agent_cmd = [
                remote_py if ssh_host else py,
                "-m", "robosched.runtime.agent",
                "--node-id", nid,
                "--coordinator-url", agent_coord_url,
                "--backend", backend,
                "--gpu-device", str(n["gpu_device"]),
                "--concurrency", str(n["concurrency"]),
                "--replicas", str(n["replicas"]),
                "--base-port", str(base_port),
                "--local-scratch", str(n_scratch),
                "--heartbeat-interval-s", str(heartbeat_interval_s),
                "--auth-token", auth_token,
            ]
            if backend == "roboscope":
                agent_cmd += [
                    "--benchmark", benchmark,
                    "--suite", suite,
                    "--episodes", str(episodes),
                    "--checkpoint", str(effective_checkpoint),
                    "--runtime", str(runtime_dir),
                    "--policy-cmd", str(policy_cmd),
                    "--policy-cwd", str(policy_cwd or Path(".")),
                    "--eval-mode", str(eval_mode),
                ]
                if tasks:
                    agent_cmd += ["--tasks", tasks]
            elif backend in ("cmd", "persistent-cmd"):
                agent_cmd += [
                    "--cmd", str(cmd_template),
                    "--benchmark", benchmark,
                    "--suite", suite,
                ]
                if cmd_cwd:
                    agent_cmd += ["--cmd-cwd", str(cmd_cwd)]
                if cmd_timeout_s is not None:
                    agent_cmd += ["--cmd-timeout-s", str(cmd_timeout_s)]
            else:
                agent_cmd += [
                    "--python-backend", str(python_backend),
                    "--backend-config-json", backend_config_json,
                ]
            if profile:
                agent_cmd += ["--profile"]
            if tune_concurrency:
                agent_cmd += ["--tune-concurrency"]
            if elastic_gpu:
                agent_cmd += ["--elastic-gpu", "--reserve-vram-gib", str(reserve_vram_gib)]
            if n.get("cpu_set"):
                agent_cmd += ["--cpu-set", str(n["cpu_set"])]
            if nid in slowdowns:
                after_s, target_k = slowdowns[nid]
                agent_cmd += [
                    "--slowdown-after-s", str(after_s),
                    "--slowdown-concurrency", str(target_k),
                ]

            lf = (output_dir / f"{nid}.log").open("w", encoding="utf-8")
            node_logs.append(lf)

            if ssh_host:
                pp_export = f"PYTHONPATH={shlex.quote(env['PYTHONPATH'])} " if env.get("PYTHONPATH") else ""
                worker_export = "".join(f"{k}={shlex.quote(v)} " for k, v in libero_env.items())
                remote_cmd_str = pp_export + worker_export + " ".join(shlex.quote(a) for a in agent_cmd)
                ssh_cmd = [
                    "ssh", "-nT",
                    "-o", "BatchMode=yes",
                    "-o", "ConnectTimeout=8",
                    "-o", "ClearAllForwardings=yes",
                    "-o", "StrictHostKeyChecking=yes",
                    ssh_host,
                    remote_cmd_str,
                ]
                p = subprocess.Popen(
                    ssh_cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True
                )
            else:
                n_scratch.mkdir(parents=True, exist_ok=True)
                p = subprocess.Popen(
                    agent_cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True
                )
            node_procs.append((nid, p))

        # Detect exit without an extra polling interval at both ends of shutdown.
        exited = threading.Event()
        for child in [coord_proc] + [p for _, p in node_procs]:
            threading.Thread(target=_signal_exit, args=(child, exited), daemon=True).start()
        last_status_t = 0.0
        notified = False
        while True:
            alive_nodes = [(nid, p) for nid, p in node_procs if p.poll() is None]
            if not allow_node_crash:
                for nid, p in node_procs:
                    rc = p.poll()
                    if rc is not None and rc != 0:
                        raise RuntimeError(
                            f"Node {nid} exited with rc={rc}; see {output_dir / (nid + '.log')}"
                        )
            crc = coord_proc.poll()
            if crc is not None and crc != 0:
                raise RuntimeError(
                    f"Coordinator exited with rc={crc}; see {output_dir / 'coordinator.log'}"
                )
            if not alive_nodes and crc == 0:
                break
            if not alive_nodes and not notified and all(p.returncode == 0 for _, p in node_procs):
                notify_workers_exited()
                notified = True
            if allow_node_crash and not alive_nodes and crc is None:
                # Coordinator may be in its post-completion shutdown_grace_s sleep; wait briefly.
                try:
                    if coord_proc.wait(timeout=10.0) == 0:
                        break
                except subprocess.TimeoutExpired:
                    pass
                raise RuntimeError("All nodes exited before coordinator completed.")

            now = time.monotonic()
            if status_interval_s > 0 and (now - last_status_t) >= status_interval_s:
                last_status_t = now
                try:
                    st = http_json(f"{local_coord_url}/status", timeout_s=3.0, auth_token=auth_token)
                    eta = f"eta={st['eta_s']}s" if st.get("eta_s") is not None else "eta=--"
                    print(
                        f"  [live t={st['elapsed_s']:5.1f}s] phase={st['phase']:<12} "
                        f"done={st['completed_items']}/{st['total_items']} "
                        f"SR={st['live_success_rate']*100:5.1f}% {eta} "
                        f"steals={st['rebalance_steals']} faults={st['fault_recoveries']}",
                        flush=True,
                    )
                except Exception:
                    pass
            exited.wait(min(0.5, status_interval_s) if status_interval_s > 0 else 0.5)
            exited.clear()
    finally:
        for _, p in node_procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except Exception:
                    p.terminate()
        if coord_proc.poll() is None:
            coord_proc.terminate()
        deadline_kill = time.monotonic() + 5.0
        for _, p in node_procs:
            rem = max(0.1, deadline_kill - time.monotonic())
            try:
                p.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    p.kill()
                p.wait(timeout=5)
        try:
            coord_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            coord_proc.kill()
            coord_proc.wait()
        for t in tunnels:
            t.stop()
        for lf in node_logs:
            lf.close()
        coord_log.close()
        if profile:
            profiling.collect(output_dir, [n for n, _ in node_procs], started, ready_at)

    summary_path = output_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(
        f"=== COMPLETED: {summary['policy']} (pilot={summary['pilot_mode']}, "
        f"start={summary.get('start_mode', 'barrier')}) -> {output_dir} ===",
        flush=True,
    )
    print(
        f"makespan={summary['makespan_s']}s  wall_total={summary.get('wall_total_s', summary['makespan_s'])}s  "
        f"pilot={summary['pilot_s']}s  SR={summary['success_rate']*100:.1f}% "
        f"({summary['successes']}/{summary['total_episodes']})  "
        f"steps/s={summary['aggregate_steps_per_s']}  "
        f"tail_idle={summary['tail_idle_ratio']*100:.1f}%  "
        f"imbalance={summary['load_imbalance_factor']:.3f}x  "
        f"mid_rebal={summary.get('mid_run_rebalance_items', 0)}  "
        f"steals={summary['rebalance_steals']}  spec_wins={summary.get('speculative_wins', 0)}  "
        f"faults={summary['fault_recoveries']}  switches={summary['task_switches_total']}  "
        f"rpc={summary['coordinator_rpc']['mean_ms']}ms  "
        f"verified={summary['integrity']['coverage_verified']}",
        flush=True,
    )
    if summary.get("savi"):
        s = summary["savi"]
        print(f"Selection {s['decision']}  retained={s['retained']}  skipped={summary['pruned_items']}")
        if summary["pruned_items"]:
            print("SR covers completed records only. Check per_checkpoint.is_complete before reporting scores.")
    for nid, info in sorted(summary["per_node"].items()):
        print(
            f"  {nid:<8} (gpu={info['gpu_device']} K={info['concurrency']} g={info['replicas']} "
            f"{info['status']}): ep={info['completed_episodes']:2d} steps={info['completed_steps']:5d} "
            f"finish={info['finish_s']:6.2f}s idle={info['tail_idle_s']:6.2f}s "
            f"rate={info['effective_rate_steps_s']:5.1f} steps/s "
            f"in={info['steals_taken']} out={info['steals_given']}",
            flush=True,
        )
    return summary
