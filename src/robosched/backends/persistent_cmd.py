"""Persistent subprocess worker backend (`--backend persistent-cmd`) with zero model reload.

Solves the primary limitation of cold per-episode subprocess wrappers (`--backend cmd`):
each worker slot spawns ONE persistent process per GPU node that loads the VLA model
and simulator runtime ONCE, then streams work items over line-delimited JSON on stdin/stdout.

Protocol (stdin -> worker, one JSON object per line):
  - {"cmd": "run", "item_id": ..., "group_id": ..., "checkpoint_id": ...,
     "checkpoint": ..., "policy_seed": ..., "deterministic": true, "payload": {...}}
  - {"cmd": "switch_checkpoint", "checkpoint_id": ..., "checkpoint": ...}
  - {"cmd": "shutdown"}

Protocol (worker -> stdout, one JSON object per line):
  - Optional live progress (powers Censored-Bimodal Survival ERT):
    {"type": "progress", "item_id": ..., "step": 140, "max_steps": 520}
  - Terminal result:
    {"type": "result", "item_id": ..., "success": true, "steps": 168,
     "elapsed_s": 3.4, "progress": 1.0, "max_steps": 520}
  - Checkpoint switch ack:
    {"type": "switch_ack", "checkpoint_id": ..., "reload_s": 1.2}
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from robosched.backends.base import EvalBackend
from robosched.backends.command import (
    build_task_episode_items,
    format_shell_cmd,
    load_items_jsonl,
    parse_task_list,
)
from robosched.backends.worker_io import WorkerClosed, WorkerIO, WorkerTimeout
from robosched.core.types import WorkItemSpec


def _safe_cancel_filename(item_id: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in item_id) + ".cancel"


class _PersistentWorkerSlot:
    """Manages one long-lived worker subprocess bound to a GPU slot with crash auto-respawn."""

    def __init__(
        self,
        *,
        worker_id: int,
        cmd_template: str,
        gpu_device: str,
        scratch_dir: Path,
        cwd: Path | None,
        timeout_s: float | None,
        set_cuda_visible_devices: bool,
        max_restarts: int = 2,
    ) -> None:
        self.worker_id = int(worker_id)
        self.cmd_template = cmd_template
        self.gpu_device = str(gpu_device)
        self.scratch_dir = Path(scratch_dir)
        self.cancel_dir = self.scratch_dir / ".cancel"
        self.cwd = cwd
        self.timeout_s = timeout_s
        self.set_cuda_visible_devices = set_cuda_visible_devices
        self.max_restarts = max(0, int(max_restarts))
        self._lock = threading.Lock()
        self._aborting = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._io: WorkerIO | None = None
        self._active_checkpoint: str | None = None
        self._active_checkpoint_path: str | None = None
        self.restarts = 0

    def start(self) -> None:
        if self._aborting.is_set():
            raise RuntimeError("Persistent worker is shutting down")
        if self._proc is not None and self._proc.poll() is None:
            return
        self.stop(force=True)
        self.cancel_dir.mkdir(parents=True, exist_ok=True)
        cmd = format_shell_cmd(
            self.cmd_template,
            {
                "gpu": self.gpu_device,
                "worker_id": self.worker_id,
                "scratch": str(self.scratch_dir),
            },
        )
        env = os.environ.copy()
        if self.set_cuda_visible_devices and self.gpu_device.lower() not in ("", "cpu", "none"):
            env["CUDA_VISIBLE_DEVICES"] = self.gpu_device
        env["ROBOSCHED_GPU"] = self.gpu_device
        env["ROBOSCHED_WORKER_ID"] = str(self.worker_id)
        env["ROBOSCHED_SCRATCH_DIR"] = str(self.scratch_dir)
        env["ROBOSCHED_CANCEL_DIR"] = str(self.cancel_dir)
        self._proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=str(self.cwd) if self.cwd else None,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        self._io = WorkerIO(self._proc, self.worker_id)
        # Abort may have arrived during Popen, before the child was visible.
        if self._aborting.is_set():
            self.stop(force=True)
            raise RuntimeError("Persistent worker is shutting down")
        self._active_checkpoint = None
        self._active_checkpoint_path = None

    def request_abort(self) -> None:
        # The I/O owner can be blocked with the slot lock held and no
        # deadline. Wake it via EOF. Only that owner closes its selector,
        # reaps the process and clears the slot.
        self._aborting.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def _deadline(self):
        return None if self.timeout_s is None else time.monotonic() + self.timeout_s

    def _switch(self, checkpoint_id, checkpoint_path, deadline):
        self.start()
        if (self._active_checkpoint, self._active_checkpoint_path) == (checkpoint_id, checkpoint_path):
            return 0.0
        t0 = time.monotonic()
        assert self._io is not None
        self._io.send({"cmd": "switch_checkpoint", "checkpoint_id": checkpoint_id,
                       "checkpoint": checkpoint_path}, deadline)
        while True:
            msg = self._io.read(deadline)
            if msg.get("type") in ("switch_ack", "ack", "ok"):
                if msg.get("checkpoint_id", checkpoint_id) != checkpoint_id:
                    raise RuntimeError("Mismatched checkpoint acknowledgement")
                self._active_checkpoint = checkpoint_id
                self._active_checkpoint_path = checkpoint_path
                return float(msg.get("reload_s", time.monotonic() - t0))
            if msg.get("type") == "error":
                raise RuntimeError(f"Worker switch_checkpoint error: {msg.get('error')}")

    def switch_checkpoint(self, checkpoint_id: str, checkpoint_path: str | None) -> float:
        with self._lock:
            try:
                return self._switch(checkpoint_id, checkpoint_path, self._deadline())
            except BaseException:
                self.stop(force=True)
                raise

    def _run_item_once(
        self,
        item: WorkItemSpec,
        *,
        deadline: float | None,
        checkpoint_path: str | None = None,
        progress_cb: Callable[[str, int, int | None], None] | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        assert self._io is not None
        self._io.send(
            {
                "cmd": "run",
                "item_id": item.item_id,
                "group_id": item.group_id,
                "ordinal": item.ordinal,
                "checkpoint_id": item.checkpoint_id,
                "checkpoint": checkpoint_path,
                "suite_id": item.suite_id,
                "policy_seed": item.effective_policy_seed(),
                "env_seed": item.effective_env_seed(),
                "deterministic": item.deterministic,
                "max_steps": item.max_steps,
                "payload": dict(item.payload),
            },
            deadline,
        )
        while True:
            msg = self._io.read(deadline)
            if msg.get("item_id", item.item_id) != item.item_id:
                raise RuntimeError(f"Mismatched reply for {item.item_id}")
            mtype = msg.get("type", "result")
            if mtype == "progress":
                if progress_cb is not None:
                    step = int(msg.get("step", 0))
                    raw_max = msg.get("max_steps", item.max_steps)
                    max_s = int(raw_max) if raw_max is not None else None
                    progress_cb(item.item_id, step, max_s)
                continue
            if mtype == "error":
                raise RuntimeError(
                    f"Persistent worker {self.worker_id} error on {item.item_id}: {msg.get('error')}"
                )
            if mtype != "result":
                raise RuntimeError(f"Unexpected persistent worker reply type: {mtype}")
            # Terminal result!
            elapsed = time.monotonic() - t0
            if "records" in msg and isinstance(msg["records"], list):
                out = {
                    "item_id": item.item_id,
                    "group_id": item.group_id,
                    "checkpoint_id": item.checkpoint_id,
                    "suite_id": item.suite_id,
                    "worker_id": self.worker_id,
                    "records": msg["records"],
                }
                if isinstance(msg.get("metadata"), dict):
                    out["metadata"] = msg["metadata"]
                return out
            rec: dict[str, Any] = {
                "record_id": str(msg.get("record_id") or f"{item.item_id}-r0"),
                "group_id": item.group_id,
                "success": msg.get("success", False),
                "steps": max(1, int(msg.get("steps", 1))),
                "elapsed_s": float(msg.get("elapsed_s", elapsed)),
                "metrics": dict(msg.get("metrics") or {}),
            }
            if msg.get("progress") is not None:
                rec["progress"] = float(msg["progress"])
            if msg.get("max_steps") is not None or item.max_steps is not None:
                rec["max_steps"] = int(msg.get("max_steps") or item.max_steps or 0)
            if msg.get("cancelled"):
                rec["cancelled"] = True
            out = {
                "item_id": item.item_id,
                "group_id": item.group_id,
                "checkpoint_id": item.checkpoint_id,
                "suite_id": item.suite_id,
                "worker_id": self.worker_id,
                "records": [rec],
            }
            if isinstance(msg.get("metadata"), dict):
                out["metadata"] = msg["metadata"]
            return out

    def run_item(
        self,
        item: WorkItemSpec,
        *,
        checkpoint_path: str | None = None,
        progress_cb: Callable[[str, int, int | None], None] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            deadline = self._deadline()
            checkpoint = self._active_checkpoint
            path = self._active_checkpoint_path
            for attempt in range(self.max_restarts + 1):
                try:
                    self.start()
                    if checkpoint is not None and self._active_checkpoint is None:
                        self._switch(checkpoint, path, deadline)
                    return self._run_item_once(
                        item, deadline=deadline, checkpoint_path=checkpoint_path, progress_cb=progress_cb,
                    )
                except WorkerTimeout as exc:
                    self.stop(force=True)
                    raise WorkerTimeout(f"{exc} after {self.timeout_s}s on item {item.item_id}") from exc
                except (RuntimeError, OSError) as exc:
                    crashed = (isinstance(exc, (WorkerClosed, BrokenPipeError))
                               or self._proc is None or self._proc.poll() is not None)
                    self.stop(force=True)
                    if self._aborting.is_set() or not crashed or attempt >= self.max_restarts:
                        raise
                    self.restarts += 1

    def stop(self, *, force: bool = False) -> None:
        proc, pipes = self._proc, self._io
        self._proc = self._io = None
        if proc is None:
            return
        if not force and proc.poll() is None and pipes is not None:
            try:
                deadline = time.monotonic() + 3.0
                pipes.send({"cmd": "shutdown"}, deadline)
                proc.wait(timeout=max(0, deadline - time.monotonic()))
            except (OSError, RuntimeError, subprocess.TimeoutExpired):
                pass
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)
                proc.wait(timeout=2.0)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                proc.wait()
        if pipes is not None:
            pipes.close()
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


class PersistentCommandBackend(EvalBackend):
    """Long-lived multi-process command backend keeping VLA models & sims warm in memory."""

    name = "persistent-cmd"

    def __init__(
        self,
        *,
        cmd_template: str,
        items: list[WorkItemSpec],
        cwd: Path | None = None,
        timeout_s: float | None = None,
        set_cuda_visible_devices: bool = True,
        benchmark: str = "persistent-cmd",
        suite: str = "default",
    ) -> None:
        if not cmd_template or not cmd_template.strip():
            raise ValueError("cmd_template must be non-empty for PersistentCommandBackend")
        self.cmd_template = cmd_template
        self._items = list(items)
        self.cwd = Path(cwd) if cwd else None
        self.timeout_s = float(timeout_s) if timeout_s is not None and timeout_s > 0 else None
        self.set_cuda_visible_devices = bool(set_cuda_visible_devices)
        self.benchmark = benchmark
        self.suite = suite
        self._slots: dict[int, _PersistentWorkerSlot] = {}
        self._checkpoint_paths: dict[str, str] = {}
        self._progress_cb: Callable[[str, int, int | None], None] | None = None
        self._cancel_dir: Path | None = None

    @classmethod
    def from_args(
        cls,
        *,
        cmd_template: str,
        items_jsonl: Path | None = None,
        tasks: str | None = None,
        episodes: int = 1,
        cwd: Path | None = None,
        timeout_s: float | None = None,
        benchmark: str = "persistent-cmd",
        suite: str = "default",
    ) -> "PersistentCommandBackend":
        if items_jsonl is not None:
            items = load_items_jsonl(Path(items_jsonl))
            suite_name = suite if suite != "default" else Path(items_jsonl).stem
        elif tasks:
            task_list = parse_task_list(tasks)
            items = build_task_episode_items(task_list, episodes)
            suite_name = suite
        else:
            raise ValueError("PersistentCommandBackend requires either --items-jsonl or --tasks")
        return cls(
            cmd_template=cmd_template,
            items=items,
            cwd=cwd,
            timeout_s=timeout_s,
            benchmark=benchmark,
            suite=suite_name,
        )

    def set_progress_callback(self, cb: Callable[[str, int, int | None], None] | None) -> None:
        self._progress_cb = cb

    def list_items(self) -> list[WorkItemSpec]:
        return list(self._items)

    def setup_node(
        self,
        *,
        gpu_device: str,
        concurrency: int,
        scratch_dir: Path,
    ) -> None:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        self._cancel_dir = scratch_dir / ".cancel"
        self._cancel_dir.mkdir(parents=True, exist_ok=True)
        try:
            for wid in range(concurrency):
                slot = _PersistentWorkerSlot(
                    worker_id=wid,
                    cmd_template=self.cmd_template,
                    gpu_device=gpu_device,
                    scratch_dir=scratch_dir,
                    cwd=self.cwd,
                    timeout_s=self.timeout_s,
                    set_cuda_visible_devices=self.set_cuda_visible_devices,
                )
                self._slots[wid] = slot
                slot.start()
        except BaseException:
            self.teardown_node()
            raise

    def cancel_item(self, item_id: str) -> bool:
        """Signal cooperative cancellation to persistent workers via lock-free flag file."""
        if self._cancel_dir is None:
            return False
        try:
            self._cancel_dir.mkdir(parents=True, exist_ok=True)
            (self._cancel_dir / _safe_cancel_filename(item_id)).write_text("1", encoding="utf-8")
            return True
        except OSError:
            return False

    def switch_checkpoint(self, checkpoint_id: str, checkpoint_path: str | None = None) -> float:
        started = time.monotonic()
        max_reload = 0.0
        for slot in self._slots.values():
            dt = slot.switch_checkpoint(checkpoint_id, checkpoint_path)
            max_reload = max(max_reload, dt)
        if checkpoint_path is not None:
            self._checkpoint_paths[checkpoint_id] = checkpoint_path
        # Sequential loads take the sum of their actual wall times.
        return max(max_reload, time.monotonic() - started)

    def abort_pending(self) -> None:
        """Stop private worker process groups before joining execution threads."""
        for slot in self._slots.values():
            slot.request_abort()

    def teardown_node(self) -> None:
        slots = list(self._slots.values())
        if len(slots) > 1 and os.environ.get("ROBOSCHED_PARALLEL_CLOSE") == "1":
            # Called only after the agent's execution pool has drained.
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(32, len(slots))) as pool:
                list(pool.map(lambda slot: slot.stop(), slots))
        else:
            for slot in slots:
                slot.stop()
        self._slots.clear()

    def execute_item(
        self,
        item: WorkItemSpec,
        *,
        worker_id: int,
        gpu_device: str,
        scratch_dir: Path,
    ) -> dict[str, Any]:
        slot = self._slots.get(worker_id)
        if slot is None:
            slot = _PersistentWorkerSlot(
                worker_id=worker_id,
                cmd_template=self.cmd_template,
                gpu_device=gpu_device,
                scratch_dir=scratch_dir,
                cwd=self.cwd,
                timeout_s=self.timeout_s,
                set_cuda_visible_devices=self.set_cuda_visible_devices,
            )
            slot.start()
            self._slots[worker_id] = slot
        ckpt_path = self._checkpoint_paths.get(item.checkpoint_id)
        return slot.run_item(
            item,
            checkpoint_path=ckpt_path,
            progress_cb=self._progress_cb,
        )

    def aggregate(self, completed_results: list[dict[str, Any]]) -> dict[str, Any]:
        all_recs = [r for wr in completed_results for r in (wr.get("records") or [])]
        total = len(all_recs)
        succ = sum(1 for r in all_recs if r.get("success"))
        steps = sum(int(r.get("steps", 0)) for r in all_recs)
        by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in all_recs:
            by_group[str(r.get("group_id", "default"))].append(r)
        per_group = {}
        for gid, recs in sorted(by_group.items()):
            n = len(recs)
            g_succ = sum(1 for r in recs if r.get("success"))
            per_group[gid] = {
                "episodes": n,
                "success_rate": round(g_succ / max(1, n), 6),
                "mean_steps": round(sum(int(r.get("steps", 0)) for r in recs) / max(1, n), 2),
                "mean_elapsed_s": round(
                    sum(float(r.get("elapsed_s", 0.0)) for r in recs) / max(1, n), 3
                ),
            }
        return {
            "benchmark": self.benchmark,
            "suite": self.suite,
            "total_records": total,
            "successes": succ,
            "success_rate": round(succ / max(1, total), 6),
            "total_steps": steps,
            "per_group": per_group,
        }
