"""OpenPI / `vla-eval` WebSocket + msgpack policy protocol adapter.

Directly connects RoboSched's distributed scheduler to any model server speaking the
standard OpenPI / Physical Intelligence (`pi0`, `pi0.5`, `OpenVLA-OFT`, `vla-eval`)
WebSocket + msgpack wire protocol—while adding:
- Separate environment reset and policy noise seeds
- Action-chunk stride stepping (skipping redundant frame transfers within a chunk)
- Live per-step progress callbacks feeding Coordinator's Censored-Bimodal Survival ERT
"""

from __future__ import annotations

import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable

from robosched.backends.base import EvalBackend
from robosched.core.types import WorkItemSpec
from robosched import profiling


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

        self.close()
        self._ws = ws_connect(self.uri, open_timeout=self.timeout_s,
                              close_timeout=min(10.0, self.timeout_s), max_size=None)
        self.server_metadata = {}
        try:
            raw_meta = self._ws.recv(timeout=self.timeout_s)
            if isinstance(raw_meta, str):
                raise RuntimeError(f"OpenPI handshake error: {raw_meta}")
            meta = self._unpacker(raw_meta)
            if isinstance(meta, dict):
                self.server_metadata = meta
            return self.server_metadata
        except BaseException:
            self.close()
            raise

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        if self._ws is None:
            profiling.call("openpi.connect", self.connect)
        try:
            payload = profiling.call("openpi.encode", self._packer, obs)
            profiling.count("request_bytes", len(payload))
            profiling.call("openpi.send", self._ws.send, payload)
            raw = profiling.call("openpi.receive", self._ws.recv, timeout=self.timeout_s)
            if isinstance(raw, str):
                raise RuntimeError(f"OpenPI server error: {raw}")
            profiling.count("response_bytes", len(raw))
            resp = profiling.call("openpi.decode", self._unpacker, raw)
        except BaseException:
            # A late response must not be paired with the following observation.
            self.close()
            raise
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
        reuse_policy_client: bool = False,
        benchmark: str = "openpi",
        suite: str = "default",
    ) -> None:
        self._items = list(items)
        self._env_factory = env_factory
        self._policy_client_factory = policy_client_factory
        if type(reuse_policy_client) is not bool:
            raise TypeError("reuse_policy_client must be boolean")
        self.reuse_policy_client = reuse_policy_client
        self._idle = {}
        self.action_chunk_horizon = max(1, int(action_chunk_horizon))
        self.progress_stride = max(1, int(progress_stride))
        self.benchmark = benchmark
        self.suite = suite
        self._progress_cb: Callable[[str, int, int | None], None] | None = None

    def set_progress_callback(self, cb: Callable[[str, int, int | None], None] | None) -> None:
        self._progress_cb = cb

    def list_items(self) -> list[WorkItemSpec]:
        return list(self._items)

    @contextmanager
    def _client(self, gpu, worker_id, checkpoint):
        # The agent never runs two episodes concurrently in one worker slot.
        key = (gpu, worker_id)
        cached = self._idle.pop(key, None)
        if cached is not None and cached[0] != checkpoint:
            self._close(cached[1])
            cached = None
        if cached is not None:
            client = cached[1]
            profiling.count("clients_reused")
        else:
            client = profiling.call("openpi.client", self._policy_client_factory, gpu, worker_id)
        try:
            yield client
        except BaseException:
            self._close(client)
            raise
        if self.reuse_policy_client:
            self._idle[key] = (checkpoint, client)
        else:
            self._close(client)

    @staticmethod
    def _close(client):
        if hasattr(client, "close"):
            profiling.call("openpi.close", client.close)

    def teardown_node(self):
        with ExitStack() as stack:
            while self._idle:
                _, (_, client) = self._idle.popitem()
                stack.callback(self._close, client)

    def switch_checkpoint(self, checkpoint_id, checkpoint_path=None):
        # The external endpoint is responsible for loading the weights.
        self.teardown_node()
        return 0.0

    def execute_item(
        self,
        item: WorkItemSpec,
        *,
        worker_id: int,
        gpu_device: str,
        scratch_dir: Path,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        with ExitStack() as stack:
            env = profiling.call("openpi.env", self._env_factory, item, gpu_device)
            if hasattr(env, "close"):
                stack.callback(env.close)
            client = stack.enter_context(self._client(gpu_device, worker_id, item.checkpoint_id))
            max_steps = int(item.max_steps or getattr(env, "max_steps", 520))
            seed = item.effective_policy_seed()
            steps = 0
            success = False
            progress = 0.0
            obs = profiling.call("openpi.reset", env.reset, seed=item.effective_env_seed())
            infer = profiling.bind("openpi.infer", client.infer)
            step = profiling.bind("openpi.step", env.step)
            while steps < max_steps:
                query = dict(obs) if isinstance(obs, dict) else {"observation": obs}
                query["policy_seed"] = seed
                query.setdefault("step", steps)
                resp = infer(query)
                actions = resp.get("actions", resp.get("action"))
                if actions is None:
                    raise ValueError("Missing action chunk")
                if not isinstance(actions, (list, tuple)) and not hasattr(actions, "__len__"):
                    actions = [actions]
                chunk = list(actions)[: self.action_chunk_horizon]
                if not chunk:
                    raise ValueError("Policy returned an empty action chunk")
                done = False
                for act in chunk:
                    obs, _rew, done, info = step(act)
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
