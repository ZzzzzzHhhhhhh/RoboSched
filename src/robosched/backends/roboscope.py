"""Generalized zero-invasive backend wrapping ANY benchmark registered in RoboScope Kit."""

from __future__ import annotations

import shlex
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robosched.core.types import WorkItemSpec

from .base import EvalBackend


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
        try:
            self.pool.stop()
        except Exception:
            pass

        self.backend.checkpoint_path = new_ckpt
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
        new_pool = InferencePool(
            adapter=inference,
            gpu_devices=(self.gpu_device,),
            base_port=self.base_port,
            output_dir=self.scratch_dir / "servers",
            ready_timeout_s=self.ready_timeout_s,
        )
        new_pool.scale(self.replicas, ready_timeout_s=self.ready_timeout_s)
        new_pool.ensure_healthy(ready_timeout_s=self.ready_timeout_s)
        self.pool = new_pool
        RoboScopeBackend._write_child_pids(self.scratch_dir, self.pool, self.workers)
        return time.monotonic() - t0

    def stop(self) -> None:
        try:
            self.queue.request_stop()
        except Exception:
            pass
        for mp in self.workers.values():
            try:
                if mp.process.poll() is None:
                    mp.process.wait(timeout=15)
            except Exception:
                try:
                    mp.stop()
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
        queue = WorkQueue(scratch_dir / "queue")
        state_dir = scratch_dir / "worker-state"
        state_dir.mkdir(parents=True, exist_ok=True)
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
        pool = InferencePool(
            adapter=inference,
            gpu_devices=(gpu_device,),
            base_port=base_port,
            output_dir=scratch_dir / "servers",
            ready_timeout_s=ready_timeout_s,
        )

        workers: dict[int, Any] = {}
        t0 = time.monotonic()
        try:
            pool.scale(replicas, ready_timeout_s=ready_timeout_s)
            pool.ensure_healthy(ready_timeout_s=ready_timeout_s)
            policy_load_s = time.monotonic() - t0
            execution_contract = inference.execution_contract()
            self._write_child_pids(scratch_dir, pool, workers)

            t1 = time.monotonic()
            for wid in range(concurrency):
                rid = wid % replicas
                ctx = WorkerContext(
                    worker_id=wid,
                    gpu_slot=0,
                    gpu_device=gpu_device,
                    replica_id=rid,
                    replica_port=base_port + rid,
                    replica_socket=pool.contexts[rid].socket_path,
                    queue_dir=queue.root,
                    state_dir=state_dir,
                    output_dir=scratch_dir,
                    execution_contract=execution_contract,
                )
                pspec = adapter.worker_process(ctx)
                log_path = scratch_dir / "workers" / f"worker-{wid:03d}.log"
                workers[wid] = start_process(pspec, log_path, ready_timeout_s)
            self._write_child_pids(scratch_dir, pool, workers)

            deadline = time.monotonic() + ready_timeout_s
            while time.monotonic() < deadline:
                if all((state_dir / f"worker-{wid:03d}.json").is_file() for wid in workers):
                    break
                for wid, mp in workers.items():
                    if mp.process.poll() is not None:
                        raise RuntimeError(
                            f"worker {wid} exited early rc={mp.process.returncode}\n"
                            f"{mp.failure_detail()}"
                        )
                time.sleep(0.05)
            else:
                raise TimeoutError("RoboScope workers did not become ready before timeout")

            worker_ready_s = time.monotonic() - t1
            self._write_child_pids(scratch_dir, pool, workers)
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

    @staticmethod
    def _write_child_pids(scratch_dir: Path, pool: Any, workers: dict[int, Any]) -> None:
        try:
            import json as _json
            child_pids = [
                int(mp.process.pid)
                for mp in list(pool.processes.values()) + list(workers.values())
                if getattr(mp, "process", None) is not None and mp.process.pid
            ]
            (scratch_dir / "child_pids.json").write_text(
                _json.dumps({"pids": child_pids}) + "\n", encoding="utf-8"
            )
        except Exception:
            pass
