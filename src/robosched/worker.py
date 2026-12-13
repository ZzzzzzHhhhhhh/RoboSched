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

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TextIO


def _safe_cancel_filename(item_id: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in item_id) + ".cancel"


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
