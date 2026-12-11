"""OpenPI / `vla-eval` WebSocket + msgpack policy protocol adapter.

Directly connects RoboSched's distributed scheduler to any model server speaking the
standard OpenPI / Physical Intelligence (`pi0`, `pi0.5`, `OpenVLA-OFT`, `vla-eval`)
WebSocket + msgpack wire protocol—while adding:
- Deterministic `policy_seed` propagation for unbiased speculative tail backups
- Action-chunk stride stepping (skipping redundant frame transfers within a chunk)
- Live per-step progress callbacks feeding Coordinator's Censored-Bimodal Survival ERT
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from robosched.backends.base import EvalBackend
from robosched.core.types import WorkItemSpec


class OpenPIWebSocketClient:
    """Thin lazy-imported client for OpenPI / `vla-eval` WebSocket + msgpack servers."""

    def __init__(self, uri: str, *, timeout_s: float = 60.0) -> None:
        self.uri = uri
        self.timeout_s = float(timeout_s)
        self._ws: Any = None
        self._packer: Any = None
        self._unpacker: Any = None
        self.server_metadata: dict[str, Any] = {}

    def connect(self) -> dict[str, Any]:
        try:
            import msgpack  # type: ignore
            from websockets.sync.client import connect as ws_connect  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "OpenPIWebSocketClient requires optional dependencies `websockets` and `msgpack`. "
                "Install with: pip install 'robosched[openpi]'"
            ) from exc

        try:
            import msgpack_numpy  # type: ignore

            self._packer = msgpack_numpy.packb
            self._unpacker = msgpack_numpy.unpackb
        except ImportError:
            self._packer = msgpack.packb
            self._unpacker = msgpack.unpackb

        self._ws = ws_connect(self.uri, open_timeout=self.timeout_s, max_size=None)
        # Standard OpenPI handshake: server immediately sends metadata msgpack frame.
        raw_meta = self._ws.recv()
        if isinstance(raw_meta, (bytes, bytearray)):
            meta = self._unpacker(raw_meta)
            if isinstance(meta, dict):
                self.server_metadata = meta
        return self.server_metadata

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        if self._ws is None:
            self.connect()
        payload = self._packer(obs)
        self._ws.send(payload)
        raw = self._ws.recv()
        if isinstance(raw, str):
            raise RuntimeError(f"OpenPI server error: {raw}")
        resp = self._unpacker(raw)
        if not isinstance(resp, dict):
            return {"actions": resp}
        return resp

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None


class OpenPIEpisodeBackend(EvalBackend):
    """Adapter pairing an OpenPI/vla-eval policy endpoint with any closed-loop env factory."""

    name = "openpi"

    def __init__(
        self,
        *,
        items: list[WorkItemSpec],
        env_factory: Callable[[WorkItemSpec, str], Any],
        policy_client_factory: Callable[[str, int], Any],
        action_chunk_horizon: int = 8,
        progress_stride: int = 16,
        benchmark: str = "openpi",
        suite: str = "default",
    ) -> None:
        self._items = list(items)
        self._env_factory = env_factory
        self._policy_client_factory = policy_client_factory
        self.action_chunk_horizon = max(1, int(action_chunk_horizon))
        self.progress_stride = max(1, int(progress_stride))
        self.benchmark = benchmark
        self.suite = suite
        self._progress_cb: Callable[[str, int, int | None], None] | None = None

    def set_progress_callback(self, cb: Callable[[str, int, int | None], None] | None) -> None:
        self._progress_cb = cb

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
        t0 = time.monotonic()
        env = self._env_factory(item, gpu_device)
        client = self._policy_client_factory(gpu_device, worker_id)
        max_steps = int(item.max_steps or getattr(env, "max_steps", 520))
        seed = item.effective_policy_seed()
        steps = 0
        success = False
        progress = 0.0
        try:
            obs = env.reset(seed=seed)
            while steps < max_steps:
                query = dict(obs) if isinstance(obs, dict) else {"observation": obs}
                query.setdefault("policy_seed", seed)
                query.setdefault("step", steps)
                resp = client.infer(query)
                actions = resp.get("actions", resp.get("action"))
                if not isinstance(actions, (list, tuple)) and not hasattr(actions, "__len__"):
                    actions = [actions]
                chunk = list(actions)[: self.action_chunk_horizon]
                done = False
                for act in chunk:
                    obs, _rew, done, info = env.step(act)
                    steps += 1
                    info_d = info if isinstance(info, dict) else {}
                    if info_d.get("success"):
                        success = True
                    if info_d.get("progress") is not None:
                        progress = max(progress, float(info_d["progress"]))
                    if done or steps >= max_steps:
                        break
                if self._progress_cb is not None and (steps % self.progress_stride == 0 or done):
                    self._progress_cb(item.item_id, steps, max_steps)
                if done:
                    break
        finally:
            if hasattr(env, "close"):
                env.close()
            if hasattr(client, "close"):
                client.close()

        elapsed_s = time.monotonic() - t0
        if success:
            progress = 1.0
        return {
            "item_id": item.item_id,
            "group_id": item.group_id,
            "checkpoint_id": item.checkpoint_id,
            "worker_id": worker_id,
            "records": [
                {
                    "record_id": f"{item.item_id}-r0",
                    "group_id": item.group_id,
                    "success": success,
                    "steps": max(1, steps),
                    "elapsed_s": elapsed_s,
                    "progress": progress,
                    "max_steps": max_steps,
                }
            ],
        }

    def aggregate(self, completed_results: list[dict[str, Any]]) -> dict[str, Any]:
        all_recs = [r for wr in completed_results for r in (wr.get("records") or [])]
        total = len(all_recs)
        succ = sum(1 for r in all_recs if r.get("success"))
        steps = sum(int(r.get("steps", 0)) for r in all_recs)
        return {
            "benchmark": self.benchmark,
            "suite": self.suite,
            "total_records": total,
            "successes": succ,
            "success_rate": round(succ / max(1, total), 6),
            "total_steps": steps,
        }
