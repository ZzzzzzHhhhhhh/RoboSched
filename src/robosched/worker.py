"""5-line Worker SDK (`robosched.worker`) for `--backend persistent-cmd`.

Turns ANY existing Python evaluation loop (MuJoCo, RoboCasa, Isaac Lab, ManiSkill,
SimplerEnv, Genesis, custom VLA / RL scripts) into a zero-reload persistent RoboSched
worker with:
- Automatic JSONL stdin/stdout protocol handling
- Stray stdout protection (redirects print/library logs during `eval_fn` to `sys.stderr`
  so MuJoCo / PyTorch / HuggingFace warnings never corrupt the JSONL channel)
- Live intra-episode step progress (`ctx.report_progress(step, max_steps=...)`)
- Cooperative speculative cancellation (`ctx.is_cancelled()`, ~5us lock-free check)
- Barrier-free mid-run checkpoint hot-swapping (`load_ckpt_fn`)

Example (5 lines):
    from robosched.worker import EpisodeContext, run_worker_loop

    def eval_episode(ctx: EpisodeContext) -> dict:
        ...
        ctx.report_progress(step, max_steps=520)
        if ctx.is_cancelled():
            return {"success": False, "steps": step, "cancelled": True}
        return {"success": ok, "steps": step}

    if __name__ == "__main__":
        run_worker_loop(eval_episode)
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TextIO


def _safe_cancel_filename(item_id: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in item_id) + ".cancel"


def _hash_value(hasher: "hashlib._Hash", value: Any) -> None:
    """Deterministically feed any observation, action, or state payload into a SHA-256 stream."""
    if value is None:
        hasher.update(b"N")
    elif isinstance(value, bool):
        hasher.update(b"B1" if value else b"B0")
    elif isinstance(value, int):
        hasher.update(b"I" + str(value).encode("ascii") + b";")
    elif isinstance(value, float):
        hasher.update(b"F" + struct.pack("<d", value))
    elif isinstance(value, str):
        raw = value.encode("utf-8")
        hasher.update(b"S" + struct.pack("<Q", len(raw)) + raw)
    elif isinstance(value, (bytes, bytearray, memoryview)):
        raw_view = memoryview(value).cast("B")
        hasher.update(b"Y" + struct.pack("<Q", len(raw_view)))
        hasher.update(raw_view)
    elif hasattr(value, "tobytes") and hasattr(value, "shape") and hasattr(value, "dtype"):
        shape_tag = ",".join(str(int(d)) for d in value.shape).encode("ascii")
        dtype_tag = str(value.dtype).encode("ascii")
        raw = value.tobytes()
        hasher.update(b"A" + dtype_tag + b":" + shape_tag + b":" + struct.pack("<Q", len(raw)))
        hasher.update(raw)
    elif isinstance(value, dict):
        hasher.update(b"D" + struct.pack("<Q", len(value)))
        for k in sorted(value.keys(), key=str):
            _hash_value(hasher, str(k))
            _hash_value(hasher, value[k])
    elif isinstance(value, (list, tuple)):
        hasher.update(b"L" + struct.pack("<Q", len(value)))
        for item in value:
            _hash_value(hasher, item)
    else:
        raw = repr(value).encode("utf-8")
        hasher.update(b"R" + struct.pack("<Q", len(raw)) + raw)


class TrajectoryDigest:
    """Benchmark-agnostic SHA-256 trajectory digest compatible with `robosched audit-pairs`.

    Records cryptographic digests for policy inputs, executed actions, and simulator
    states across any simulator (MuJoCo, SAPIEN, RoboCasa, CALVIN, ManiSkill, Isaac Lab)
    using only Python standard-library primitives.
    """

    def __init__(self, record_id: str) -> None:
        self.record_id = str(record_id)
        self._inputs = hashlib.sha256()
        self._actions = hashlib.sha256()
        self._states = hashlib.sha256()
        self._counts = {"inputs": 0, "actions": 0, "states": 0}

    def record_input(self, *values: Any) -> None:
        """Hash one policy query input (images, proprioception, instruction, etc.)."""
        self._counts["inputs"] += 1
        self._inputs.update(struct.pack("<Q", self._counts["inputs"]))
        for v in values:
            _hash_value(self._inputs, v)

    def record_action(self, *values: Any) -> None:
        """Hash one executed action or action chunk."""
        self._counts["actions"] += 1
        self._actions.update(struct.pack("<Q", self._counts["actions"]))
        for v in values:
            _hash_value(self._actions, v)

    def record_state(self, *values: Any) -> None:
        """Hash one simulator state transition (state vector, reward, done flag, etc.)."""
        self._counts["states"] += 1
        self._states.update(struct.pack("<Q", self._counts["states"]))
        for v in values:
            _hash_value(self._states, v)

    def digests(self) -> dict[str, str]:
        """Return `{inputs, actions, states}` hex digests (raises if any stream is empty)."""
        missing = [k for k, n in self._counts.items() if n == 0]
        if missing:
            raise ValueError(
                f"TrajectoryDigest for {self.record_id!r} has empty streams: {missing}"
            )
        return {
            "inputs": self._inputs.hexdigest(),
            "actions": self._actions.hexdigest(),
            "states": self._states.hexdigest(),
        }

    def to_metadata(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return the `metadata` dict expected by `robosched audit-pairs --require-trajectory`."""
        meta = dict(extra or {})
        existing = dict(meta.get("robosched_trajectory_v1") or {})
        existing[self.record_id] = self.digests()
        meta["robosched_trajectory_v1"] = existing
        return meta


@dataclass
class EpisodeContext:
    """Context passed to a persistent worker's `eval_fn(ctx)`."""

    item_id: str
    group_id: str
    ordinal: int = 0
    checkpoint_id: str = "default"
    checkpoint: str | None = None
    suite_id: str = "default"
    policy_seed: int = 0
    deterministic: bool = False
    max_steps: int | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    gpu_device: str = "0"
    worker_id: int = 0
    scratch_dir: Path | None = None
    env_seed: int | None = None
    _emit_fn: Callable[[dict[str, Any]], None] | None = field(default=None, repr=False)
    _cancel_file: Path | None = field(default=None, repr=False)

    @property
    def task(self) -> str:
        return str(self.payload.get("task", self.group_id))

    @property
    def episode(self) -> int:
        return int(self.payload.get("episode", self.ordinal))

    def report_progress(self, step: int, max_steps: int | None = None) -> None:
        """Emit live step progress to Coordinator (powers Censored-Bimodal Survival ERT)."""
        if self._emit_fn is None:
            return
        self._emit_fn(
            {
                "type": "progress",
                "item_id": self.item_id,
                "step": int(step),
                "max_steps": int(max_steps) if max_steps is not None else self.max_steps,
            }
        )

    def is_cancelled(self) -> bool:
        """Return True if Coordinator cancelled this redundant speculative copy."""
        return self._cancel_file is not None and self._cancel_file.exists()

    def trajectory_digest(self, record_id: str | None = None) -> TrajectoryDigest:
        """Create a TrajectoryDigest bound to this item's canonical record ID."""
        return TrajectoryDigest(record_id or f"{self.item_id}-r0")


def run_worker_loop(
    eval_fn: Callable[[EpisodeContext], dict[str, Any]],
    *,
    load_ckpt_fn: Callable[[str, str | None], Any] | None = None,
    setup_fn: Callable[[], Any] | None = None,
    teardown_fn: Callable[[], Any] | None = None,
    redirect_stdout_to_stderr: bool = True,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Run the RoboSched `--backend persistent-cmd` JSONL worker event loop.

    Args:
        eval_fn: Called once per work item; returns a dict with at least
            `{"success": bool, "steps": int}` (plus optional `elapsed_s`, `progress`,
            `max_steps`, `metrics`, or full `records`).
        load_ckpt_fn: Optional `(checkpoint_id, checkpoint_path)` hot-reload callback
            invoked on `switch_checkpoint` commands.
        setup_fn: Optional one-time initialization hook executed before reading commands.
        teardown_fn: Optional cleanup hook executed on `shutdown` or EOF.
        redirect_stdout_to_stderr: When True (default), redirects `sys.stdout` to
            `sys.stderr` while user callbacks run so stray `print()` or simulator logs
            never corrupt the JSONL protocol stream.
    """
    in_stream = stdin if stdin is not None else sys.stdin
    proto_out = stdout if stdout is not None else sys.stdout

    def _emit(obj: dict[str, Any]) -> None:
        proto_out.write(json.dumps(obj) + "\n")
        proto_out.flush()

    gpu_device = os.environ.get("ROBOSCHED_GPU", "0")
    worker_id = int(os.environ.get("ROBOSCHED_WORKER_ID", "0"))
    scratch_raw = os.environ.get("ROBOSCHED_SCRATCH_DIR")
    scratch_dir = Path(scratch_raw) if scratch_raw else None
    cancel_dir_raw = os.environ.get("ROBOSCHED_CANCEL_DIR")
    cancel_dir = Path(cancel_dir_raw) if cancel_dir_raw else (
        (scratch_dir / ".cancel") if scratch_dir is not None else None
    )

    saved_stdout = sys.stdout
    try:
        if redirect_stdout_to_stderr and stdout is None:
            sys.stdout = sys.stderr
        if setup_fn is not None:
            setup_fn()

        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            msg = json.loads(line)
            cmd = msg.get("cmd")
            if cmd == "shutdown":
                break
            if cmd == "switch_checkpoint":
                t0 = time.monotonic()
                ck_id = str(msg.get("checkpoint_id", "default"))
                ck_path = msg.get("checkpoint")
                try:
                    if load_ckpt_fn is not None:
                        load_ckpt_fn(ck_id, ck_path)
                    _emit(
                        {
                            "type": "switch_ack",
                            "checkpoint_id": ck_id,
                            "reload_s": round(time.monotonic() - t0, 4),
                        }
                    )
                except Exception as exc:
                    _emit({"type": "error", "checkpoint_id": ck_id, "error": str(exc)})
                continue
            if cmd == "run":
                item_id = str(msg["item_id"])
                cancel_file = (
                    (cancel_dir / _safe_cancel_filename(item_id))
                    if cancel_dir is not None
                    else None
                )
                ctx = EpisodeContext(
                    item_id=item_id,
                    group_id=str(msg.get("group_id", "default")),
                    ordinal=int(msg.get("ordinal", 0)),
                    checkpoint_id=str(msg.get("checkpoint_id", "default")),
                    checkpoint=msg.get("checkpoint"),
                    suite_id=str(msg.get("suite_id", "default")),
                    policy_seed=int(msg.get("policy_seed", 0)),
                    env_seed=msg.get("env_seed"),
                    deterministic=bool(msg.get("deterministic", False)),
                    max_steps=int(msg["max_steps"]) if msg.get("max_steps") is not None else None,
                    payload=dict(msg.get("payload") or {}),
                    gpu_device=gpu_device,
                    worker_id=worker_id,
                    scratch_dir=scratch_dir,
                    _emit_fn=_emit,
                    _cancel_file=cancel_file,
                )
                t0 = time.monotonic()
                try:
                    out = dict(eval_fn(ctx) or {})
                    out.setdefault("type", "result")
                    out.setdefault("item_id", item_id)
                    out.setdefault("elapsed_s", round(time.monotonic() - t0, 4))
                    out.setdefault("steps", 1)
                    out.setdefault("success", False)
                    _emit(out)
                except Exception as exc:
                    _emit({"type": "error", "item_id": item_id, "error": str(exc)})
    finally:
        if teardown_fn is not None:
            try:
                teardown_fn()
            except Exception:
                pass
        sys.stdout = saved_stdout
