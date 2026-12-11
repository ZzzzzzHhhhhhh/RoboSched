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

import json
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
        self._proc: subprocess.Popen[str] | None = None
        self._active_checkpoint: str | None = None
        self._active_checkpoint_path: str | None = None
        self.restarts = 0

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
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
            text=True,
            bufsize=1,
            start_new_session=True,
        )

    def _send(self, msg: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

    def _read_json_line(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                rc = self._proc.poll()
                err = ""
                if self._proc.stderr is not None:
                    try:
                        err = self._proc.stderr.read()[-1000:]
                    except Exception:
                        pass
                raise RuntimeError(
                    f"Persistent worker {self.worker_id} exited unexpectedly (rc={rc}): {err.strip()}"
                )
            text = line.strip()
            if not text.startswith("{"):
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj

    def switch_checkpoint(self, checkpoint_id: str, checkpoint_path: str | None) -> float:
        with self._lock:
            self.start()
            if self._active_checkpoint == checkpoint_id:
                return 0.0
            t0 = time.monotonic()
            self._send(
                {
                    "cmd": "switch_checkpoint",
                    "checkpoint_id": checkpoint_id,
                    "checkpoint": checkpoint_path,
                }
            )
            while True:
                msg = self._read_json_line()
                if msg.get("type") in ("switch_ack", "ack", "ok"):
                    self._active_checkpoint = checkpoint_id
                    self._active_checkpoint_path = checkpoint_path
                    return float(msg.get("reload_s", time.monotonic() - t0))
                if msg.get("type") == "error":
                    raise RuntimeError(f"Worker switch_checkpoint error: {msg.get('error')}")

    def _run_item_once(
        self,
        item: WorkItemSpec,
        *,
        checkpoint_path: str | None = None,
        progress_cb: Callable[[str, int, int | None], None] | None = None,
    ) -> dict[str, Any]:
        self.start()
        t0 = time.monotonic()
        self._send(
            {
                "cmd": "run",
                "item_id": item.item_id,
                "group_id": item.group_id,
                "ordinal": item.ordinal,
                "checkpoint_id": item.checkpoint_id,
                "checkpoint": checkpoint_path,
                "suite_id": item.suite_id,
                "policy_seed": item.effective_policy_seed(),
                "deterministic": item.deterministic,
                "max_steps": item.max_steps,
                "payload": dict(item.payload),
            }
        )
        while True:
            if self.timeout_s is not None and (time.monotonic() - t0) > self.timeout_s:
                self.stop(force=True)
                raise RuntimeError(
                    f"Persistent worker {self.worker_id} timed out after {self.timeout_s}s "
                    f"on item {item.item_id}"
                )
            msg = self._read_json_line()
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
            # Terminal result!
            elapsed = time.monotonic() - t0
            if "records" in msg and isinstance(msg["records"], list):
                return {
                    "item_id": item.item_id,
                    "group_id": item.group_id,
                    "checkpoint_id": item.checkpoint_id,
                    "worker_id": self.worker_id,
                    "records": msg["records"],
                }
            rec: dict[str, Any] = {
                "record_id": str(msg.get("record_id") or f"{item.item_id}-r0"),
                "group_id": item.group_id,
                "success": bool(msg.get("success", False)),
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
            return {
                "item_id": item.item_id,
                "group_id": item.group_id,
                "checkpoint_id": item.checkpoint_id,
                "worker_id": self.worker_id,
                "records": [rec],
            }

    def run_item(
        self,
        item: WorkItemSpec,
        *,
        checkpoint_path: str | None = None,
        progress_cb: Callable[[str, int, int | None], None] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            attempts = 0
            while True:
                try:
                    return self._run_item_once(
                        item,
                        checkpoint_path=checkpoint_path,
                        progress_cb=progress_cb,
                    )
                except (RuntimeError, BrokenPipeError, OSError) as exc:
                    crashed = self._proc is None or self._proc.poll() is not None
                    if not crashed or attempts >= self.max_restarts:
                        raise
                    attempts += 1
                    self.restarts += 1
                    self.stop(force=True)
                    self.start()
                    if self._active_checkpoint is not None:
                        prev_ck = self._active_checkpoint
                        prev_path = self._active_checkpoint_path
                        self._active_checkpoint = None
                        self._send(
                            {
                                "cmd": "switch_checkpoint",
                                "checkpoint_id": prev_ck,
                                "checkpoint": prev_path,
                            }
                        )
                        while True:
                            ack = self._read_json_line()
                            if ack.get("type") in ("switch_ack", "ack", "ok"):
                                self._active_checkpoint = prev_ck
                                break
                            if ack.get("type") == "error":
                                raise exc

    def stop(self, *, force: bool = False) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if not force and proc.poll() is None and proc.stdin is not None:
            try:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=3.0)
            except Exception:
                pass
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
                proc.wait()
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
            slot.start()
            self._slots[wid] = slot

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
        if checkpoint_path is not None:
            self._checkpoint_paths[checkpoint_id] = checkpoint_path
        max_reload = 0.0
        for slot in self._slots.values():
            dt = slot.switch_checkpoint(checkpoint_id, checkpoint_path)
            max_reload = max(max_reload, dt)
        return max_reload

    def teardown_node(self) -> None:
        for slot in list(self._slots.values()):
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
