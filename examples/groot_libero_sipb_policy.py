"""RoboScope Kit SIPB Policy adapter for GR00T-N1.7 on LIBERO.

Replaces v8's single-request-only `groot_libero_paired_policy.py` (`max_batch_size=1`)
with Schedule-Invariant Pipelined Micro-Batching (SIPB):
  1. Canonical (B*, L*) shape lock (left-padded tokenizer sequence) + per-(ep,step) RNG
  2. Post-collation tensor padding (`pad_collated_batch`: zero CPU prep on dummy slots)
  3. Configurable coalescing wait window (`SIPB_WAIT_MS`, default 15.0ms when GPU is
     idle; fires immediately at full B*). Optional `SIPB_MODE=sipb_paced` enables
     slack-aware background thread prep; default `SIPB_MODE=sipb_sync` avoids Python
     GIL contention with fine-grained PyTorch op dispatch.

Zero modifications to VLA weights, architecture, precision, or CUDA kernels.

Environment variables:
  SIPB_MODE        : "sipb_sync" (default), "sipb_paced", "dynamic", or "b1"
  SIPB_BATCH_SIZE  : canonical batch width B* (default 8)
  SIPB_SEQ_LEN     : canonical left-padded sequence length L* (default 160)
  SIPB_WAIT_MS     : max coalescing window when batch < B* (default 15.0)
  SIPB_SEED        : base deterministic seed (default 97)
  SIPB_STATS_PATH  : optional JSON file to write batching & timing telemetry on unload
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from queue import Empty, Queue
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")

for env_key in ("GR00T_REPO_PATH", "ROBOSCOPE_KIT_SRC"):
    path = os.environ.get(env_key, "")
    if path and os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
from roboscope_kit import (
    ActionChunk,
    Observation,
    Policy,
    PolicyCapabilities,
    PolicyServer,
    SessionContext,
)

from robosched.serving.sipb import (
    PerItemRandnContext,
    pad_collated_batch,
    pad_sequence_tensors,
    query_seed,
)


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).copy()
    q[3] = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def _build_obs_dict(
    obs_tuples: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]],
) -> dict[str, Any]:
    b = len(obs_tuples)
    primaries = np.stack([t[0] for t in obs_tuples], axis=0)[:, None, ...]
    wrists = np.stack([t[1] for t in obs_tuples], axis=0)[:, None, ...]
    xs, ys, zs, rolls, pitches, yaws, grippers, instructions = [], [], [], [], [], [], [], []
    for _, _, state, lang in obs_tuples:
        xyz = state[0:3]
        rpy = _quat2axisangle(state[3:7])
        grip = state[7:9]
        xs.append(xyz[0])
        ys.append(xyz[1])
        zs.append(xyz[2])
        rolls.append(rpy[0])
        pitches.append(rpy[1])
        yaws.append(rpy[2])
        grippers.append(grip)
        instructions.append([lang])
    return {
        "video": {"image": primaries, "wrist_image": wrists},
        "state": {
            "x": np.asarray(xs, dtype=np.float32).reshape(b, 1, 1),
            "y": np.asarray(ys, dtype=np.float32).reshape(b, 1, 1),
            "z": np.asarray(zs, dtype=np.float32).reshape(b, 1, 1),
            "roll": np.asarray(rolls, dtype=np.float32).reshape(b, 1, 1),
            "pitch": np.asarray(pitches, dtype=np.float32).reshape(b, 1, 1),
            "yaw": np.asarray(yaws, dtype=np.float32).reshape(b, 1, 1),
            "gripper": np.stack(grippers, axis=0).astype(np.float32).reshape(b, 1, 2),
        },
        "language": {"annotation.human.action.task_description": instructions},
    }


class GrootN17LiberoSIPBPolicy(Policy):
    def __init__(
        self,
        *,
        mode: str | None = None,
        canonical_b: int | None = None,
        canonical_l: int | None = None,
        execute_horizon: int = 8,
        base_seed: str | None = None,
        stats_path: str | None = None,
    ) -> None:
        self.mode = mode or os.environ.get("SIPB_MODE", "sipb_sync")
        self.execute_horizon = int(execute_horizon)
        default_b = 1 if self.mode == "b1" else int(os.environ.get("SIPB_BATCH_SIZE", "8"))
        self.canonical_b = int(canonical_b) if canonical_b is not None else default_b
        default_l = int(os.environ.get("SIPB_SEQ_LEN", "160")) if self.mode.startswith("sipb") else 0
        self.canonical_l = int(canonical_l) if canonical_l is not None else default_l
        self.base_seed = base_seed or os.environ.get("SIPB_SEED", "97")
        self.stats_path = stats_path if stats_path is not None else os.environ.get("SIPB_STATS_PATH", "")
        self.policy: Any = None
        self.pad_id: int = 151643

        self.calls = 0
        self.real_queries = 0
        self.padded_slots = 0
        self.overlapped_batches = 0
        self.real_b_hist: Counter[int] = Counter()
        self.prep_ms_sum = 0.0
        self.gpu_ms_sum = 0.0
        self.wait_ms_sum = 0.0
        self.decode_ms_sum = 0.0

    def load(self, context: SessionContext) -> PolicyCapabilities:
        import torch
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        torch.manual_seed(int(self.base_seed))
        np.random.seed(int(self.base_seed))
        self.policy = Gr00tPolicy(
            EmbodimentTag.LIBERO_PANDA, str(context.checkpoint_path), device="cuda:0"
        )
        try:
            tok = self.policy.processor.processor.tokenizer
            if tok.pad_token_id is not None:
                self.pad_id = int(tok.pad_token_id)
        except Exception:
            pass
        return PolicyCapabilities(
            supported_benchmarks=("libero",),
            required_features=(
                "images.primary",
                "images.wrist",
                "state.proprioception",
                "language.instruction",
            ),
            supported_suites={
                "libero": (
                    "libero_spatial",
                    "libero_object",
                    "libero_goal",
                    "libero_10",
                    "libero_90",
                ),
            },
            supported_action_chunk_sizes=(self.execute_horizon,),
            action_representations={"libero": "libero.delta-eef-v1"},
            observation_strides={"libero": self.execute_horizon},
            max_batch_size=self.canonical_b,
            coalesce_action_requests=(self.mode != "b1"),
            policy_name=f"gr00t-n1.7-{self.mode}-b{self.canonical_b}",
        )

    def prepare_batch(self, observations: tuple[Observation, ...]):
        import torch
        from gr00t.data.types import MessageType
        from gr00t.policy.gr00t_policy import _rec_to_dtype

        t0 = time.perf_counter()
        real_b = len(observations)
        tuples, seeds = [], []
        for obs in observations:
            f = obs.features
            tuples.append(
                (
                    np.asarray(f["images.primary"], dtype=np.uint8),
                    np.asarray(f["images.wrist"], dtype=np.uint8),
                    np.asarray(f["state.proprioception"], dtype=np.float32).reshape(-1),
                    str(f["language.instruction"]),
                )
            )
            seeds.append(query_seed(self.base_seed, obs.episode_id, obs.step))
        if self.mode.startswith("sipb") and real_b < self.canonical_b:
            pad_n = self.canonical_b - real_b
            self.padded_slots += pad_n
            seeds.extend([seeds[0]] * pad_n)

        obs_dict = _build_obs_dict(tuples)
        unb = self.policy._unbatch_observation(obs_dict)
        states, proc_inputs = [], []
        for o in unb:
            sd = self.policy._to_vla_step_data(o)
            states.append(sd.states)
            proc_inputs.append(
                self.policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": sd}])
            )
        collated = self.policy.collate_fn(proc_inputs)
        if self.canonical_l > 0:
            pad_sequence_tensors(collated, self.canonical_l, self.pad_id, pad_side="left")
        if self.mode.startswith("sipb") and real_b < self.canonical_b:
            collated = pad_collated_batch(collated, real_b, self.canonical_b)
        collated = _rec_to_dtype(collated, dtype=torch.bfloat16)
        batched_states = {
            k: np.stack([s[k] for s in states], axis=0)
            for k in self.policy.modality_configs["state"].modality_keys
        }
        prep_ms = (time.perf_counter() - t0) * 1000.0
        self.prep_ms_sum += prep_ms
        return collated, batched_states, seeds, real_b, prep_ms

    def run_gpu(
        self,
        collated: dict[str, Any],
        batched_states: dict[str, np.ndarray],
        seeds: list[int],
        real_b: int,
    ) -> tuple[ActionChunk, ...]:
        import torch

        t0 = time.perf_counter()
        if self.mode != "dynamic":
            with torch.inference_mode(), PerItemRandnContext(seeds) as ctx:
                pred = self.policy.model.get_action(**collated)
                norm_act = pred["action_pred"][:real_b].float().cpu().numpy()
            if ctx.used != 1:
                raise RuntimeError(f"Expected 1 batched noise draw, observed {ctx.used}")
        else:
            with torch.inference_mode():
                pred = self.policy.model.get_action(**collated)
                norm_act = pred["action_pred"][:real_b].float().cpu().numpy()
        self.gpu_ms_sum += (time.perf_counter() - t0) * 1000.0
        self.calls += 1
        self.real_queries += real_b
        self.real_b_hist[real_b] += 1

        td0 = time.perf_counter()
        unnorm = self.policy.processor.decode_action(
            norm_act, self.policy.embodiment_tag, batched_states
        )
        h = self.execute_horizon
        keys = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
        chunks = []
        for i in range(real_b):
            parts = []
            for k in keys:
                arr = np.asarray(unnorm[k], dtype=np.float32)
                arr_i = arr[i] if arr.ndim == 3 else (arr[i][:, None] if arr.ndim == 2 else arr[:, None])
                parts.append(arr_i[:h, :1])
            act = np.concatenate(parts, axis=-1)
            g_val = np.where(2.0 * act[:, 6] - 1.0 >= 0.0, 1.0, -1.0)
            act[:, 6] = -g_val
            chunks.append(ActionChunk(np.ascontiguousarray(act, dtype=np.float32)))
        self.decode_ms_sum += (time.perf_counter() - td0) * 1000.0
        return tuple(chunks)

    def act(self, observation: Observation) -> ActionChunk:
        return self.act_batch((observation,))[0]

    def act_batch(self, observations: tuple[Observation, ...]) -> tuple[ActionChunk, ...]:
        collated, batched_states, seeds, real_b, _ = self.prepare_batch(observations)
        return self.run_gpu(collated, batched_states, seeds, real_b)

    def summary(self) -> dict[str, Any]:
        """Read counters without unloading the model or changing its random streams."""
        return {
            "mode": self.mode,
            "canonical_b": self.canonical_b,
            "canonical_l": self.canonical_l,
            "calls": self.calls,
            "real_queries": self.real_queries,
            "padded_slots": self.padded_slots,
            "avg_real_b": round(self.real_queries / max(1, self.calls), 3),
            "prep_ms_total": round(self.prep_ms_sum, 2),
            "gpu_ms_total": round(self.gpu_ms_sum, 2),
            "decode_ms_total": round(self.decode_ms_sum, 2),
            "wait_ms_total": round(self.wait_ms_sum, 2),
            "overlapped_batches": self.overlapped_batches,
            "real_b_hist": {str(k): v for k, v in sorted(self.real_b_hist.items())},
        }

    def unload(self) -> None:
        summary = self.summary()
        print(f"[sipb-groot] {json.dumps(summary)}", file=sys.stderr, flush=True)
        if self.stats_path:
            Path(self.stats_path).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


class SlackPacedSIPBServer(PolicyServer):
    """Slack-aware GPU-paced PolicyServer preventing premature batch splitting."""

    def __init__(self, policy: GrootN17LiberoSIPBPolicy, socket_path: str | Path, wait_ms: float) -> None:
        super().__init__(policy, socket_path)
        self.wait_s = max(0.0, float(wait_ms) / 1000.0)
        self._gpu_lock = threading.Lock()
        self._gpu_busy = False
        self._gpu_start_ts = 0.0
        self._ema_gpu_s = 0.145
        self._ema_prep_s = 0.045

    def _collect_batch_paced(self, deferred):
        first = deferred if deferred is not None else self._batch_queue.get()
        deferred = None
        if first is None:
            return None, None, True, False
        pending = [first]
        stopping = False
        episodes: set[str] = set()
        maximum = self.capabilities.max_batch_size if self.capabilities is not None else 1

        def _ep_of(item):
            payload = item[0].get("payload")
            obs = payload.get("observation") if isinstance(payload, dict) else None
            return obs.get("episode_id") if isinstance(obs, dict) else None

        ep0 = _ep_of(first)
        if isinstance(ep0, str):
            episodes.add(ep0)

        t_open = time.monotonic()
        was_paced = False
        while len(pending) < maximum:
            now = time.monotonic()
            with self._gpu_lock:
                busy = self._gpu_busy
                g_start = self._gpu_start_ts
                ema_g = self._ema_gpu_s
                ema_p = self._ema_prep_s
            if busy and self.policy.mode == "sipb_paced":
                was_paced = True
                slack_s = max(0.0, ema_g - ema_p * 1.15)
                deadline = max(t_open + self.wait_s, g_start + slack_s)
            else:
                deadline = t_open + self.wait_s

            try:
                item = self._batch_queue.get_nowait()
            except Empty:
                rem = deadline - now
                if rem <= 0.0:
                    break
                try:
                    item = self._batch_queue.get(timeout=min(rem, 0.005))
                except Empty:
                    continue
            if item is None:
                stopping = True
                break
            ep = _ep_of(item)
            if not isinstance(ep, str) or ep in episodes:
                deferred = item
                break
            episodes.add(ep)
            pending.append(item)

        self.policy.wait_ms_sum += (time.monotonic() - t_open) * 1000.0
        return pending, deferred, stopping, was_paced

    def _parse_pending(self, pending):
        import uuid
        from roboscope_kit.policy import validate_observation
        from roboscope_kit.protocol import validate_version
        from roboscope_kit.server import PolicyState

        valid = []
        for req, fut in pending:
            req_id = str(req.get("request_id") or uuid.uuid4())
            try:
                validate_version(req)
                self._require_state("act", PolicyState.READY)
                context, capabilities = self._loaded_contract()
                obs = Observation.from_dict(req["payload"]["observation"])
                validate_observation(obs, context.benchmark, capabilities)
            except Exception as exc:
                fut.set_result(self._error_response(exc, request_id=req_id, operation="act"))
            else:
                valid.append((req_id, obs, fut))
        return valid

    def _batch_actions(self) -> None:
        from roboscope_kit.policy import validate_action_chunk

        if self.policy.mode != "sipb_paced":
            deferred = None
            while True:
                pending, deferred, stopping, _ = self._collect_batch_paced(deferred)
                if pending is None:
                    return
                with self._request_lock:
                    self._handle_action_batch(pending)
                if stopping and deferred is None:
                    return
            return

        ready_q: Queue[Any] = Queue(maxsize=1)

        def _prep_stage() -> None:
            deferred = None
            try:
                while True:
                    pending, deferred, stopping, was_paced = self._collect_batch_paced(deferred)
                    if pending is None:
                        break
                    valid = self._parse_pending(pending)
                    if valid:
                        try:
                            obs_tuple = tuple(v[1] for v in valid)
                            collated, batched_states, seeds, real_b, prep_ms = self.policy.prepare_batch(obs_tuple)
                            with self._gpu_lock:
                                self._ema_prep_s = 0.7 * self._ema_prep_s + 0.3 * (prep_ms / 1000.0)
                            if was_paced:
                                self.policy.overlapped_batches += 1
                            ready_q.put((valid, collated, batched_states, seeds, real_b, None))
                        except Exception as exc:
                            ready_q.put((valid, None, None, None, 0, exc))
                    if stopping and deferred is None:
                        break
            finally:
                ready_q.put(None)

        prep_th = threading.Thread(target=_prep_stage, name="sipb-paced-prep", daemon=True)
        prep_th.start()
        try:
            while True:
                item = ready_q.get()
                if item is None:
                    break
                valid, collated, batched_states, seeds, real_b, err = item
                if err is not None:
                    for req_id, _, fut in valid:
                        if not fut.done():
                            fut.set_result(self._error_response(err, request_id=req_id, operation="act"))
                    continue
                try:
                    t_g0 = time.monotonic()
                    with self._gpu_lock:
                        self._gpu_busy = True
                        self._gpu_start_ts = t_g0
                    with self._request_lock:
                        chunks = self.policy.run_gpu(collated, batched_states, seeds, real_b)
                    g_dur = time.monotonic() - t_g0
                    with self._gpu_lock:
                        self._gpu_busy = False
                        self._ema_gpu_s = 0.7 * self._ema_gpu_s + 0.3 * g_dur
                    for (req_id, _, fut), chunk in zip(valid, chunks, strict=True):
                        validate_action_chunk(chunk, self.context.benchmark)
                        fut.set_result(self._success_response(req_id, {"action_chunk": chunk.to_dict()}))
                except Exception as exc:
                    with self._gpu_lock:
                        self._gpu_busy = False
                    for req_id, _, fut in valid:
                        if not fut.done():
                            fut.set_result(self._error_response(exc, request_id=req_id, operation="act"))
        finally:
            prep_th.join(timeout=5.0)


def main() -> None:
    policy = GrootN17LiberoSIPBPolicy()
    wait_ms = 0.0 if policy.mode == "b1" else float(os.environ.get("SIPB_WAIT_MS", "15.0"))
    server = SlackPacedSIPBServer(policy, os.environ["ROBOSCOPE_INFERENCE_SOCKET"], wait_ms=wait_ms)
    server.serve()


if __name__ == "__main__":
    main()
