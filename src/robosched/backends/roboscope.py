"""Generalized zero-invasive backend wrapping ANY benchmark registered in RoboScope Kit."""

from __future__ import annotations

import os
import shlex
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from robosched.core.types import WorkItemSpec

from .base import EvalBackend
from .replica_start import startup_pool


def _libero_worker_spec(spec: Any, contract: Any) -> Any:
    """Opt in to independent fast-mode changes for Kit's native LIBERO worker."""
    if getattr(contract, "benchmark", None) != "libero" or getattr(contract, "eval_mode", None) != "fast":
        return spec
    command = spec.command
    reuse = os.environ.get("ROBOSCHED_LIBERO_SESSION") == "1"
    rgb = os.environ.get("ROBOSCHED_LIBERO_RGB") == "1"
    camera = (
        os.environ.get("ROBOSCHED_LIBERO_CHUNK_CAMERA") == "1"
        and not getattr(contract, "step_observation_updates", True)
        and getattr(contract, "observation_stride", 1) > 1
        and not any(flag in command for flag in ("--trace-dir", "--video-dir", "--chunk-camera-rendering"))
    )
    if not (camera or reuse or rgb):
        return spec
    module = "roboscope_kit.runtime.benchmarks.libero.worker"
    if module not in command:
        raise RuntimeError("Native acceleration needs the RoboScope Kit LIBERO worker")
    if reuse or rgb:
        pos = command.index(module)
        if pos < 1 or command[pos - 1] != "-m":
            raise RuntimeError("Expected python -m for the Kit LIBERO worker")
        script = str(Path(__file__).resolve().with_name("libero_session.py"))
        mode = "both" if reuse and rgb else ("rgb" if rgb else "session")
        command = (*command[:pos - 1], script, mode, *command[pos + 1:])
    if camera:
        command = (*command, "--chunk-camera-rendering")
    return replace(spec, command=command)


class WorkerQueues:
    """One native Kit queue per simulator. Atomically publish each lease to its owner."""

    def __init__(self, root, width, factory):
        self.slots = [factory(root / f"worker-{wid:03d}") for wid in range(width)]

    def initialize(self, items):
        if items:
            raise ValueError("Per-worker queues must start empty")
        for slot in self.slots:
            slot.initialize([])

    def start(self):
        for slot in self.slots:
            slot.start()

    def request_stop(self):
        for slot in self.slots:
            slot.request_stop()

    def is_drained(self):
        return all(slot.is_drained() for slot in self.slots)

    def for_worker(self, wid):
        if type(wid) is not int or not 0 <= wid < len(self.slots):
            raise ValueError("Invalid simulator worker ID")
        return self.slots[wid]


@dataclass
class RoboScopeNodePoolHandle:
    """Live local RoboScope Kit InferencePool + Simulator Workers managed by a NodeAgent."""

    queue: Any
    pool: Any
    workers: dict[int, Any]
    policy_load_s: float
    worker_ready_s: float
    backend: "RoboScopeBackend | None" = None
    gpu_device: str = "0"
    replicas: int = 1
    base_port: int = 17200
    policy_cmd: str = ""
    policy_cwd: Path = Path(".")
    scratch_dir: Path = Path(".")
    ready_timeout_s: float = 600.0
    eval_mode: str = "fast"

    def check_health(self) -> None:
        self.pool.check()
        for wid, mp in self.workers.items():
            if mp.process.poll() is not None:
                raise RuntimeError(
                    f"worker {wid} crashed rc={mp.process.returncode}\n{mp.failure_detail()}"
                )

    def switch_checkpoint(self, new_checkpoint_path: Path) -> float:
        """Hot-swap only the InferencePool to `new_checkpoint_path` while keeping all sim workers warm.

        Because RoboScope Kit workers connect via a deterministic Unix socket derived from
        `scratch_dir / 'servers'` and reconnect per episode/step, restarting `InferencePool`
        in place swaps model weights without restarting MuJoCo/EGL simulator worker pools!
        """
        from roboscope_kit.benchmark_specs import BenchmarkName, get_benchmark_spec
        from roboscope_kit.runtime.benchmark.policy_process import PolicyProcessAdapter
        from roboscope_kit.runtime.benchmark.processes import InferencePool

        if self.backend is None:
            raise RuntimeError("RoboScopeNodePoolHandle missing backend reference for switch_checkpoint")

        new_ckpt = Path(new_checkpoint_path)
        if new_ckpt == self.backend.checkpoint_path:
            return 0.0

        t0 = time.monotonic()
        bname = BenchmarkName(self.backend.benchmark)
        spec = get_benchmark_spec(bname, self.backend.suite)
        cmd_tuple = tuple(shlex.split(self.policy_cmd))
        inference = PolicyProcessAdapter(
            command=cmd_tuple,
            checkpoint_path=new_ckpt,
            benchmark=bname,
            suite=self.backend.suite,
            benchmark_spec=spec,
            cwd=self.policy_cwd,
            load_timeout_s=self.ready_timeout_s,
            eval_mode=self.eval_mode,
        )
        new_pool = startup_pool(InferencePool)(
            adapter=inference,
            gpu_devices=(self.gpu_device,),
            base_port=self.base_port,
            output_dir=self.scratch_dir / "servers",
            ready_timeout_s=self.ready_timeout_s,
        )
        self.pool.stop()
        try:
            new_pool.scale(self.replicas, ready_timeout_s=self.ready_timeout_s)
            new_pool.ensure_healthy(ready_timeout_s=self.ready_timeout_s)
        except BaseException:
            new_pool.stop()
            raise
        self.pool = new_pool
        self.backend.checkpoint_path = new_ckpt
        return time.monotonic() - t0

    def stop(self) -> None:
        try:
            self.queue.request_stop()
        except Exception:
            pass
        deadline = time.monotonic() + 15
        for mp in self.workers.values():
            try:
                if mp.process.poll() is None:
                    mp.process.wait(timeout=max(0, deadline - time.monotonic()))
            except Exception:
                pass
            try:
                mp.stop()  # Also releases the log file and reaper registration.
            except Exception:
                pass
        try:
            self.pool.stop()
        except Exception:
            pass


class RoboScopeBackend(EvalBackend):
    """Zero-invasive adapter for all benchmarks supported by `MINT-SJTU/RoboScope-Kit`.

    Works generically across LIBERO, RoboTwin, CALVIN, RoboCasa, MetaWorld, etc. by
    going strictly through `roboscope_kit.runtime.benchmark.registry.benchmark_factory`
    rather than hardcoding a single benchmark adapter.
    """

    name = "roboscope"

    def __init__(
        self,
        *,
        benchmark: str,
        suite: str,
        runtime_dir: Path,
        episodes: int = 10,
        tasks: str | None = None,
        checkpoint_path: Path | None = None,
        output_dir: Path | None = None,
        quick_test: bool = False,
    ) -> None:
        self.benchmark = benchmark
        self.suite = suite
        self.runtime_dir = Path(runtime_dir)
        self.episodes = int(episodes)
        self.tasks = tasks
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else Path("/dev/null")
        self.output_dir = Path(output_dir) if output_dir else Path(".")
        self.quick_test = bool(quick_test)
        self._adapter = None
        self._manifest = None

    def _ensure_adapter(self) -> Any:
        if self._adapter is not None:
            return self._adapter
        from roboscope_kit.benchmark_specs import BenchmarkName
        from roboscope_kit.runtime.benchmark.factories import BenchmarkRunRequest
        from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
        from roboscope_kit.runtime.benchmark.registry import benchmark_factory
        from roboscope_kit.runtime.benchmark.selection import parse_tasks

        manifest_path = self.runtime_dir / "benchmark-manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"RoboScope benchmark manifest not found at {manifest_path}. "
                f"Verify --runtime points to an initialized RoboScope runtime directory."
            )
        self._manifest = load_benchmark_manifest(manifest_path)
        bname = BenchmarkName(self.benchmark)
        factory = benchmark_factory(bname)
        request = BenchmarkRunRequest(
            benchmark=bname,
            suite=self.suite,
            checkpoint_path=self.checkpoint_path,
            output_dir=self.output_dir,
            episodes=self.episodes,
            quick_test=self.quick_test,
            tasks=parse_tasks(self.tasks),
        )
        self._adapter = factory.create(request, self._manifest)
        return self._adapter

    def list_items(self) -> list[WorkItemSpec]:
        adapter = self._ensure_adapter()
        raw_items = adapter.work_items()
        return [
            WorkItemSpec(
                ordinal=int(w.ordinal),
                item_id=str(w.item_id),
                group_id=str(w.group_id),
                payload=dict(w.payload),
                expected_results=int(w.expected_results),
                # Kit controls policy noise internally. A replica cannot claim bitwise parity.
                deterministic=False,
            )
            for w in raw_items
        ]

    def aggregate(self, completed_results: list[dict[str, Any]]) -> dict[str, Any]:
        from dataclasses import asdict, is_dataclass
        from roboscope_kit.runtime.benchmark.schema import WorkResult, validate_terminal_accounting

        adapter = self._ensure_adapter()

        def _agg_one(raw_list: list[dict[str, Any]]) -> dict[str, Any]:
            work_results = [WorkResult.from_dict(r) for r in raw_list]
            total_records = sum(len(wr.records) for wr in work_results)
            validate_terminal_accounting(work_results, total_records)
            official = adapter.aggregate(work_results)
            if hasattr(official, "to_dict"):
                return official.to_dict()
            if is_dataclass(official):
                return asdict(official)
            if isinstance(official, dict):
                return official
            return {"raw_official": str(official)}

        # In multi-checkpoint continuous sweeps (`ck_id::item_id`), validate & aggregate per checkpoint
        # so identical official record_ids across distinct checkpoints never collide.
        by_ck: dict[str, list[dict[str, Any]]] = {}
        for r in completed_results:
            iid = str(r.get("item_id", ""))
            ck = iid.split("::", 1)[0] if "::" in iid else ""
            by_ck.setdefault(ck, []).append(r)

        if len(by_ck) == 1 and "" in by_ck:
            return _agg_one(completed_results)
        return {
            "per_checkpoint": {ck or "default": _agg_one(rows) for ck, rows in sorted(by_ck.items())}
        }

    def start_node_pool(
        self,
        *,
        gpu_device: str,
        concurrency: int,
        replicas: int,
        base_port: int,
        policy_cmd: str,
        policy_cwd: Path,
        scratch_dir: Path,
        ready_timeout_s: float = 600.0,
        eval_mode: str | None = None,
        worker_affinity: bool = False,
        adaptive_affinity: bool = False,
    ) -> RoboScopeNodePoolHandle:
        """Launch native RoboScope Kit InferencePool + Simulator Workers in `scratch_dir`."""
        from roboscope_kit.benchmark_specs import BenchmarkName, get_benchmark_spec
        from roboscope_kit.policy import DEFAULT_EVAL_MODE
        from roboscope_kit.runtime.benchmark.adapters import WorkerContext
        from roboscope_kit.runtime.benchmark.policy_process import PolicyProcessAdapter
        from roboscope_kit.runtime.benchmark.processes import InferencePool, start_process
        from roboscope_kit.runtime.benchmark.queue import WorkQueue

        self.output_dir = scratch_dir
        self._adapter = None
        adapter = self._ensure_adapter()

        scratch_dir.mkdir(parents=True, exist_ok=True)
        queue = (
            WorkerQueues(scratch_dir / "queue", concurrency, WorkQueue)
            if worker_affinity else WorkQueue(scratch_dir / "queue")
        )
        state_dir = scratch_dir / "worker-state"
        state_dir.mkdir(parents=True, exist_ok=True)
        # Readiness and progress must belong to this launch, including on resume.
        for stale in state_dir.glob("worker-*.json"):
            stale.rename(stale.with_name(f".previous-{time.time_ns()}-{stale.name}"))
        for stale in state_dir.glob("robosched-progress-*.json"):
            stale.unlink(missing_ok=True)
        queue.initialize([])

        bname = BenchmarkName(self.benchmark)
        spec = get_benchmark_spec(bname, self.suite)
        cmd_tuple = tuple(shlex.split(policy_cmd))
        resolved_eval_mode = eval_mode or DEFAULT_EVAL_MODE
        inference = PolicyProcessAdapter(
            command=cmd_tuple,
            checkpoint_path=self.checkpoint_path,
            benchmark=bname,
            suite=self.suite,
            benchmark_spec=spec,
            cwd=policy_cwd,
            load_timeout_s=ready_timeout_s,
            eval_mode=resolved_eval_mode,
        )
        pool = startup_pool(InferencePool)(
            adapter=inference,
            gpu_devices=(gpu_device,),
            base_port=base_port,
            output_dir=scratch_dir / "servers",
            ready_timeout_s=ready_timeout_s,
        )

        from . import libero_boot

        native_fast = self.benchmark == "libero" and resolved_eval_mode == "fast"
        reseed = self.benchmark == "libero" and (
            worker_affinity or os.environ.get("ROBOSCHED_LIBERO_RESEED") == "1"
        )
        if (
            self.benchmark == "libero"
            and os.environ.get("ROBOSCHED_LIBERO_MJCF_CACHE") == "1"
            and (not native_fast or os.environ.get("ROBOSCHED_LIBERO_REUSE_MODEL") == "1")
        ):
            raise ValueError("LIBERO MJCF cache requires fast mode and hard resets")
        audit = self.benchmark == "libero" and os.environ.get("ROBOSCHED_LIBERO_AUDIT") == "1"
        preload = native_fast and os.environ.get("ROBOSCHED_LIBERO_PRELOAD") == "1"
        wrap = native_fast and any(
            os.environ.get(key) == "1"
            for key in (
                "ROBOSCHED_LIBERO_EGL_MATCH", "ROBOSCHED_LIBERO_REUSE_MODEL",
                "ROBOSCHED_LIBERO_CLEAN_SOFT_RESET",
                "ROBOSCHED_LIBERO_MJCF_CACHE", "ROBOSCHED_LIBERO_PROFILE",
            )
        )

        def make_spec(wid, contract, socket):
            rid = wid % replicas
            ctx = WorkerContext(
                worker_id=wid,
                gpu_slot=0,
                gpu_device=gpu_device,
                replica_id=rid,
                replica_port=base_port + rid,
                replica_socket=socket,
                queue_dir=queue.for_worker(wid).root if worker_affinity else queue.root,
                state_dir=state_dir,
                output_dir=scratch_dir,
                execution_contract=contract,
            )
            process = adapter.worker_process(ctx)
            if reseed:
                process = replace(process, env={**process.env, "ROBOSCHED_LIBERO_RESEED": "1"})
            if adaptive_affinity and reseed:
                process = replace(process, env={
                    **process.env, "ROBOSCHED_LIBERO_PROFILE": "1",
                    "ROBOSCHED_PROGRESS_PATH": str((state_dir / f"robosched-progress-{wid:03d}.json").resolve()),
                })
            return process

        def launch(wid, process_spec):
            log_path = scratch_dir / "workers" / f"worker-{wid:03d}.log"
            return start_process(process_spec, log_path, ready_timeout_s)

        workers: dict[int, Any] = {}
        tickets = {}
        t0 = time.monotonic()
        try:
            if preload:
                from types import SimpleNamespace
                from uuid import uuid4

                # Only use the adapter's interpreter and environment. Generate all
                # config files before the first child imports the LIBERO package.
                placeholder = SimpleNamespace(action_representation="", image_sizes={})
                provisional = [
                    make_spec(wid, placeholder, scratch_dir / "unbound.sock")
                    for wid in range(concurrency)
                ]
                for wid, spec0 in enumerate(provisional):
                    ticket = (state_dir / f".preload-{uuid4().hex}.json").resolve()
                    tickets[wid] = ticket
                    workers[wid] = launch(
                        wid, libero_boot.launch_spec(spec0, ticket, 3 * ready_timeout_s)
                    )

            pool.scale(replicas, ready_timeout_s=ready_timeout_s)
            pool.ensure_healthy(ready_timeout_s=ready_timeout_s)
            policy_load_s = time.monotonic() - t0
            execution_contract = inference.execution_contract()

            t1 = time.monotonic()
            if (preload or wrap) and (
                execution_contract.benchmark != "libero" or execution_contract.eval_mode != "fast"
            ):
                raise RuntimeError("LIBERO acceleration requires a verified fast mode contract")
            if preload:
                # Do not rewrite Kit's shared config while it is still being read.
                for wid, ticket in tickets.items():
                    while not ticket.with_suffix(".ready").exists():
                        mp = workers[wid]
                        if mp.process.poll() is not None:
                            raise RuntimeError(f"LIBERO preload {wid} failed: {mp.failure_detail()}")
                        if time.monotonic() - t1 >= ready_timeout_s:
                            raise TimeoutError(f"LIBERO preload {wid} timed out")
                        time.sleep(0.02)
            specs = (
                _libero_worker_spec(
                    make_spec(wid, execution_contract, pool.contexts[wid % replicas].socket_path),
                    execution_contract,
                )
                for wid in range(concurrency)
            )
            # In preload mode finish writing all shared configs before releasing any worker.
            for wid, pspec in enumerate(list(specs) if preload else specs):
                if preload:
                    libero_boot.release(provisional[wid], pspec, tickets[wid])
                else:
                    workers[wid] = launch(wid, libero_boot.launch_spec(pspec) if wrap or reseed or audit else pspec)

            deadline = time.monotonic() + ready_timeout_s
            while time.monotonic() < deadline:
                for wid, mp in workers.items():
                    if mp.process.poll() is not None:
                        raise RuntimeError(
                            f"worker {wid} exited early rc={mp.process.returncode}\n"
                            f"{mp.failure_detail()}"
                        )
                if all((state_dir / f"worker-{wid:03d}.json").is_file() for wid in workers):
                    break
                time.sleep(0.05)
            else:
                raise TimeoutError("RoboScope workers did not become ready before timeout")

            worker_ready_s = time.monotonic() - t1
            queue.start()
            return RoboScopeNodePoolHandle(
                queue=queue,
                pool=pool,
                workers=workers,
                policy_load_s=policy_load_s,
                worker_ready_s=worker_ready_s,
                backend=self,
                gpu_device=gpu_device,
                replicas=replicas,
                base_port=base_port,
                policy_cmd=policy_cmd,
                policy_cwd=policy_cwd,
                scratch_dir=scratch_dir,
                ready_timeout_s=ready_timeout_s,
                eval_mode=resolved_eval_mode,
            )
        except BaseException:
            for mp in workers.values():
                try:
                    mp.stop()
                except Exception:
                    pass
            try:
                pool.stop()
            except Exception:
                pass
            raise
        finally:
            for ticket in tickets.values():
                for suffix in (".ready", ".tmp", ".json"):
                    ticket.with_suffix(suffix).unlink(missing_ok=True)
