"""OpenPI / `vla-eval` WebSocket policy adapter template for RoboSched.

Shows how to connect any policy server speaking the OpenPI / Physical Intelligence
(`pi0`, `pi0.5`, `OpenVLA-OFT`, `vla-eval`) WebSocket + msgpack protocol to
RoboSched's distributed scheduler with deterministic `policy_seed` propagation
and live step-progress reporting.

Install optional OpenPI client dependencies:
  pip install -e ".[openpi]"
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from robosched.backends.openpi import OpenPIEpisodeBackend, OpenPIWebSocketClient
from robosched.core.types import WorkItemSpec


class _DemoClosedLoopEnv:
    """Replace this class with your LIBERO / SimplerEnv / RoboCasa / ManiSkill env."""

    max_steps = 300

    def __init__(self, task: str, episode: int) -> None:
        self.task = task
        self.episode = episode
        self._step = 0

    def reset(self, *, seed: int) -> dict[str, Any]:
        self._step = 0
        return {
            "prompt": f"complete task {self.task}",
            "state": [0.0] * 8,
            "seed": seed,
        }

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        self._step += 1
        done = self._step >= 120
        return (
            {"prompt": f"complete task {self.task}", "state": [0.0] * 8},
            1.0 if done else 0.0,
            done,
            {"success": done, "progress": self._step / 120.0},
        )


def build_backend(config: dict[str, Any]) -> OpenPIEpisodeBackend:
    """Factory passed to `--backend python --python-backend openpi_policy_example:build_backend`."""
    tasks = list(config.get("tasks") or ["pick_cube", "open_drawer", "stack_blocks"])
    episodes = int(config.get("episodes", 10))
    base_port = int(config.get("openpi_base_port", 8000))
    host = str(config.get("openpi_host", "127.0.0.1"))

    items: list[WorkItemSpec] = []
    ordinal = 0
    for ep in range(episodes):
        for task in tasks:
            items.append(
                WorkItemSpec(
                    ordinal=ordinal,
                    item_id=f"{task}-ep-{ep:04d}",
                    group_id=task,
                    payload={"task": task, "episode": ep},
                    max_steps=300,
                    deterministic=True,
                )
            )
            ordinal += 1

    def env_factory(item: WorkItemSpec, gpu_device: str) -> Any:
        return _DemoClosedLoopEnv(
            task=str(item.payload["task"]),
            episode=int(item.payload["episode"]),
        )

    def client_factory(gpu_device: str, worker_id: int) -> OpenPIWebSocketClient:
        # Map each local GPU device to its co-located OpenPI policy server port.
        gpu_offset = int(gpu_device) if gpu_device.isdigit() else 0
        uri = f"ws://{host}:{base_port + gpu_offset}"
        return OpenPIWebSocketClient(uri)

    return OpenPIEpisodeBackend(
        items=items,
        env_factory=env_factory,
        policy_client_factory=client_factory,
        action_chunk_horizon=int(config.get("action_chunk_horizon", 8)),
        benchmark=str(config.get("benchmark", "openpi_custom")),
        suite=str(config.get("suite", "default")),
    )
