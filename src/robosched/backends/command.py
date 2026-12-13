"""Zero-code subprocess command backend (`--backend cmd`) for ANY evaluation script.

Allows users to parallelize any existing standalone simulator or evaluation script
(LIBERO, RoboTwin, SimplerEnv, ManiSkill, IsaacLab, Genesis, MuJoCo, Habitat, RL, etc.)
across local GPUs or cross-host SSH clusters without writing Python adapter code.

Example:
    robosched run --backend cmd \
      --tasks pick_cube,open_drawer,stack_blocks --episodes 20 \
      --cmd "python eval.py --task {task} --episode {episode} --out {result_json}" \
      --gpus auto --output-dir runs/my_eval
"""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from robosched.backends.base import EvalBackend
from robosched.core.types import WorkItemSpec


_PLACEHOLDER_RE = re.compile(r"([\"']?)\{([A-Za-z0-9_]+)\}([\"']?)")


def format_shell_cmd(template: str, ctx: dict[str, Any]) -> str:
    """Safely expand `{key}` placeholders in a shell command template.

    Unquoted placeholders whose string values contain whitespace or shell metacharacters
    are automatically escaped via `shlex.quote` to prevent shell injection / word splitting,
    while explicitly quoted placeholders (`'{task}'` / `\"{task}\"`) keep their surrounding
    quotes cleanly intact.
    """

    def _repl(match: re.Match[str]) -> str:
        pre, key, post = match.group(1), match.group(2), match.group(3)
        if key not in ctx:
            raise KeyError(key)
        raw = str(ctx[key])
        if pre and pre == post:
            if pre == "'":
                escaped = raw.replace("'", "'\"'\"'")
                return f"'{escaped}'"
            escaped = raw.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")
            return f'"{escaped}"'
        return f"{pre}{shlex.quote(raw)}{post}"

    return _PLACEHOLDER_RE.sub(_repl, template)


def parse_task_list(tasks_spec: str) -> list[str]:
    """Parse comma-separated task names or integer ranges (e.g. `0-9` or `pick,place`)."""
    out: list[str] = []
    for raw in tasks_spec.split(","):
        part = raw.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            if lo_s.isdigit() and hi_s.isdigit():
                lo, hi = int(lo_s), int(hi_s)
                if hi < lo:
                    raise ValueError(f"Invalid task range {part!r}")
                out.extend(f"task-{idx:04d}" for idx in range(lo, hi + 1))
                continue
        out.append(part)
    if not out:
        raise ValueError(f"Empty task specification: {tasks_spec!r}")
    return out


def load_items_jsonl(path: Path) -> list[WorkItemSpec]:
    """Load arbitrary canonical work items from a JSONL file (one JSON object per line)."""
    items: list[WorkItemSpec] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        row = json.loads(text)
        if not isinstance(row, dict):
            raise ValueError(f"Line {idx + 1} in {path} must be a JSON object")
        ordinal = len(items)
        group_id = str(
            row.get("group_id")
            or row.get("task")
            or row.get("task_id")
            or row.get("env_id")
            or "default"
        )
        item_id = str(row.get("item_id") or f"{group_id}-item-{ordinal:04d}")
        expected_results = int(row.get("expected_results", 1))
        cost_hint = float(row["cost_hint"]) if row.get("cost_hint") is not None else None
        payload = dict(row)
        payload.setdefault("task", group_id)
        payload.setdefault("episode", row.get("episode", ordinal))
        items.append(
            WorkItemSpec(
                ordinal=ordinal,
                item_id=item_id,
                group_id=group_id,
                payload=payload,
                expected_results=expected_results,
                cost_hint=cost_hint,
                checkpoint_id=str(row.get("checkpoint_id", "default")),
                suite_id=str(row.get("suite_id", "default")),
                policy_seed=row.get("policy_seed"),
                env_seed=row.get("env_seed"),
                deterministic=row.get("deterministic", False),
                max_steps=row.get("max_steps"),
            )
        )
    if not items:
        raise ValueError(f"No work items found in {path}")
    return items


def build_task_episode_items(tasks: list[str], episodes: int) -> list[WorkItemSpec]:
    """Generate canonical `(task, episode)` items interleaved by episode for fast piloting."""
    if episodes < 1:
        raise ValueError(f"episodes must be >= 1, got {episodes}")
    items: list[WorkItemSpec] = []
    ordinal = 0
    for ep in range(episodes):
        for task in tasks:
            items.append(
                WorkItemSpec(
                    ordinal=ordinal,
                    item_id=f"{task}-ep-{ep:04d}",
                    group_id=task,
                    payload={"task": task, "episode": ep, "seed": ep},
                    expected_results=1,
                )
            )
            ordinal += 1
    return items


def _parse_last_json_object(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if not (s.startswith("{") and s.endswith("}")):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


class CommandBackend(EvalBackend):
    """Subprocess-isolated backend executing a shell command template per work item.

    Template variables available inside `--cmd`:
    - `{item_id}`, `{group_id}`, `{ordinal}`, `{gpu}`, `{worker_id}`,
      `{scratch}`, `{result_json}`, plus any key from item `payload` (e.g. `{task}`,
      `{episode}`, `{seed}`, or custom columns in `--items-jsonl`).

    Result reporting (checked in order):
    1. JSON file written to `{result_json}` (or `$ROBOSCHED_RESULT_JSON`)
    2. Last JSON object line printed to stdout (e.g. `{"success": true, "steps": 142}`)
    3. Exit code fallback (`rc == 0` -> `success=True`, `steps=1`)
    """

    name = "cmd"

    def __init__(
        self,
        *,
        cmd_template: str,
        items: list[WorkItemSpec],
        cwd: Path | None = None,
        timeout_s: float | None = None,
        set_cuda_visible_devices: bool = True,
        benchmark: str = "cmd",
        suite: str = "default",
    ) -> None:
        if not cmd_template or not cmd_template.strip():
            raise ValueError("cmd_template must be non-empty for CommandBackend")
        self.cmd_template = cmd_template
        self._items = list(items)
        self.cwd = Path(cwd) if cwd else None
        self.timeout_s = float(timeout_s) if timeout_s is not None and timeout_s > 0 else None
        self.set_cuda_visible_devices = bool(set_cuda_visible_devices)
        self.benchmark = benchmark
        self.suite = suite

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
        benchmark: str = "cmd",
        suite: str = "default",
    ) -> "CommandBackend":
        if items_jsonl is not None:
            items = load_items_jsonl(Path(items_jsonl))
            suite_name = suite if suite != "default" else Path(items_jsonl).stem
        elif tasks:
            task_list = parse_task_list(tasks)
            items = build_task_episode_items(task_list, episodes)
            suite_name = suite
        else:
            raise ValueError("CommandBackend requires either --items-jsonl or --tasks")
        return cls(
            cmd_template=cmd_template,
            items=items,
            cwd=cwd,
            timeout_s=timeout_s,
            benchmark=benchmark,
            suite=suite_name,
        )

    def list_items(self) -> list[WorkItemSpec]:
        return list(self._items)

    def execute_item(
        self,
        item: WorkItemSpec,
        *,
        worker_id: int,
        gpu_device: str,
        scratch_dir: Path,
    ) -> dict[str, Any]:
        results_dir = scratch_dir / "cmd_results"
        results_dir.mkdir(parents=True, exist_ok=True)
        safe_id = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in item.item_id)
        result_json = results_dir / f"{safe_id}_w{worker_id}.json"
        if result_json.exists():
            result_json.unlink()

        fmt_ctx: dict[str, Any] = dict(item.payload)
        fmt_ctx.update(
            {
                "item_id": item.item_id,
                "group_id": item.group_id,
                "ordinal": item.ordinal,
                "env_seed": item.effective_env_seed(),
                "policy_seed": item.effective_policy_seed(),
                "checkpoint_id": item.checkpoint_id,
                "deterministic": item.deterministic,
                "gpu": gpu_device,
                "worker_id": worker_id,
                "scratch": str(scratch_dir),
                "result_json": str(result_json),
            }
        )
        try:
            cmd = format_shell_cmd(self.cmd_template, fmt_ctx)
        except KeyError as exc:
            raise ValueError(
                f"Unknown placeholder {exc} in --cmd template; available keys: {sorted(fmt_ctx)}"
            ) from exc

        env = os.environ.copy()
        if self.set_cuda_visible_devices and gpu_device.lower() not in ("", "cpu", "none"):
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_device)
        env["ROBOSCHED_GPU"] = str(gpu_device)
        env["ROBOSCHED_WORKER_ID"] = str(worker_id)
        env["ROBOSCHED_ITEM_ID"] = item.item_id
        env["ROBOSCHED_ENV_SEED"] = str(item.effective_env_seed())
        env["ROBOSCHED_POLICY_SEED"] = str(item.effective_policy_seed())
        env["ROBOSCHED_CHECKPOINT_ID"] = str(item.checkpoint_id)
        env["ROBOSCHED_GROUP_ID"] = item.group_id
        env["ROBOSCHED_RESULT_JSON"] = str(result_json)
        env["ROBOSCHED_SCRATCH_DIR"] = str(scratch_dir)

        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=str(self.cwd) if self.cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=self.timeout_s)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                time.sleep(0.5)
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                pass
            proc.wait()
            raise RuntimeError(
                f"Command timed out after {self.timeout_s}s for item {item.item_id}: {cmd}"
            ) from exc
        elapsed = time.monotonic() - t0

        parsed: dict[str, Any] | None = None
        if result_json.is_file():
            parsed = json.loads(result_json.read_text(encoding="utf-8"))
        elif stdout:
            parsed = _parse_last_json_object(stdout)

        if proc.returncode != 0 and parsed is None:
            tail_err = (stderr or stdout or "").strip().splitlines()[-10:]
            raise RuntimeError(
                f"Command failed (rc={proc.returncode}) for item {item.item_id}:\n"
                + "\n".join(tail_err)
            )

        res = parsed or {"success": proc.returncode == 0, "steps": 1, "elapsed_s": elapsed}
        if res.get("item_id", item.item_id) != item.item_id:
            raise RuntimeError(f"Mismatched command result for {item.item_id}")
        if "records" in res and isinstance(res["records"], list):
            return {
                "item_id": item.item_id,
                "group_id": item.group_id,
                "worker_id": worker_id,
                "records": res["records"],
            }
        return {
            "item_id": item.item_id,
            "group_id": item.group_id,
            "worker_id": worker_id,
            "records": [
                {
                    "record_id": str(res.get("record_id") or f"{item.item_id}-r0"),
                    "group_id": item.group_id,
                    "success": res.get("success", proc.returncode == 0),
                    "steps": max(1, int(res.get("steps", 1))),
                    "elapsed_s": float(res.get("elapsed_s", elapsed)),
                    "metrics": dict(res.get("metrics") or {}),
                }
            ],
        }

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
