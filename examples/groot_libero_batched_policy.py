"""RoboScope Kit Policy adapter for GR00T-N1.7 on LIBERO with native dynamic micro-batching (`act_batch`).

Supports both:
- `--eval-mode strict`: serial single-observation `act()` calls (B=1)
- `--eval-mode fast`: zero-delay dynamic coalesced micro-batching via `act_batch()` (up to B=12),
  delivering ~3.8x-4.7x higher single-replica GPU throughput for ~0.2-0.4 GiB extra VRAM.

Optional environment variables (only needed if packages are not installed in the policy venv):
- `GR00T_REPO_PATH`: local checkout path of `Isaac-GR00T`
- `ROBOSCOPE_KIT_SRC`: local `packages/roboscope-kit/src` path of `RoboScope-Kit`
- `GR00T_QWEN3_BACKBONE_PATH`: local backbone directory for offline loading
"""

from __future__ import annotations

import math
import os as _os
import sys

_os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

for env_key in ("GR00T_REPO_PATH", "ROBOSCOPE_KIT_SRC"):
    path = _os.environ.get(env_key, "")
    if path and _os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)

from roboscope_kit import ActionChunk, Observation, Policy, PolicyCapabilities, SessionContext, run


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).copy()
    q[3] = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


class GrootN17LiberoBatchedPolicy(Policy):
    def __init__(self, execute_horizon: int = 8, max_batch_size: int = 12) -> None:
        self.execute_horizon = int(execute_horizon)
        self.max_batch_size = int(max_batch_size)
        self.policy = None
        self._batch_calls = 0
        self._total_items = 0
        self._max_seen_batch = 0

    def load(self, context: SessionContext) -> PolicyCapabilities:
        import torch
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        torch.manual_seed(42)
        np.random.seed(42)
        self.policy = Gr00tPolicy(
            EmbodimentTag.LIBERO_PANDA,
            str(context.checkpoint_path),
            device="cuda:0",
        )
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
            max_batch_size=self.max_batch_size,
            coalesce_action_requests=True,
            policy_name="gr00t-n1.7-libero-4suite-batched",
        )

    def act(self, observation: Observation) -> ActionChunk:
        return self.act_batch((observation,))[0]

    def act_batch(self, observations: tuple[Observation, ...]) -> tuple[ActionChunk, ...]:
        import torch

        b = len(observations)
        primaries = []
        wrists = []
        xs, ys, zs, rolls, pitches, yaws, grippers = [], [], [], [], [], [], []
        instructions: list[list[str]] = []

        for obs in observations:
            f = obs.features
            primaries.append(np.asarray(f["images.primary"], dtype=np.uint8))
            wrists.append(np.asarray(f["images.wrist"], dtype=np.uint8))
            state = np.asarray(f["state.proprioception"], dtype=np.float32).reshape(-1)
            xyz = state[0:3]
            rpy = quat2axisangle(state[3:7])
            grip = state[7:9]
            xs.append(xyz[0])
            ys.append(xyz[1])
            zs.append(xyz[2])
            rolls.append(rpy[0])
            pitches.append(rpy[1])
            yaws.append(rpy[2])
            grippers.append(grip)
            instructions.append([str(f["language.instruction"])])

        obs_dict = {
            "video": {
                "image": np.stack(primaries, axis=0)[:, None, ...],
                "wrist_image": np.stack(wrists, axis=0)[:, None, ...],
            },
            "state": {
                "x": np.asarray(xs, dtype=np.float32).reshape(b, 1, 1),
                "y": np.asarray(ys, dtype=np.float32).reshape(b, 1, 1),
                "z": np.asarray(zs, dtype=np.float32).reshape(b, 1, 1),
                "roll": np.asarray(rolls, dtype=np.float32).reshape(b, 1, 1),
                "pitch": np.asarray(pitches, dtype=np.float32).reshape(b, 1, 1),
                "yaw": np.asarray(yaws, dtype=np.float32).reshape(b, 1, 1),
                "gripper": np.stack(grippers, axis=0).astype(np.float32).reshape(b, 1, 2),
            },
            "language": {
                "annotation.human.action.task_description": instructions,
            },
        }

        with torch.inference_mode():
            action_dict, _ = self.policy.get_action(obs_dict)

        self._batch_calls += 1
        self._total_items += b
        if b > self._max_seen_batch:
            self._max_seen_batch = b
        if self._batch_calls % 100 == 0:
            avg_b = self._total_items / max(1, self._batch_calls)
            print(
                f"[groot-batched] calls={self._batch_calls} items={self._total_items} "
                f"avg_B={avg_b:.2f} max_B={self._max_seen_batch}",
                file=sys.stderr,
                flush=True,
            )

        h = self.execute_horizon
        keys = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
        chunks: list[ActionChunk] = []
        for i in range(b):
            parts = []
            for k in keys:
                arr = np.asarray(action_dict[k], dtype=np.float32)
                if arr.ndim == 3:
                    arr_i = arr[i]
                elif arr.ndim == 2:
                    arr_i = arr[i][:, None]
                else:
                    arr_i = arr[:, None]
                parts.append(arr_i[:h, :1])
            actions = np.concatenate(parts, axis=-1)
            g_val = 2.0 * actions[:, 6] - 1.0
            g_val = np.where(g_val >= 0.0, 1.0, -1.0)
            actions[:, 6] = -g_val
            chunks.append(ActionChunk(np.ascontiguousarray(actions, dtype=np.float32)))
        return tuple(chunks)

    def unload(self) -> None:
        if self._batch_calls > 0:
            avg_b = self._total_items / max(1, self._batch_calls)
            print(
                f"[groot-batched] FINAL calls={self._batch_calls} items={self._total_items} "
                f"avg_B={avg_b:.2f} max_B={self._max_seen_batch}",
                file=sys.stderr,
                flush=True,
            )


if __name__ == "__main__":
    run(GrootN17LiberoBatchedPolicy(execute_horizon=8, max_batch_size=12))
