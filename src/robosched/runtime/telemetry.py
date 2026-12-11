"""Closed-loop shared-GPU telemetry & elastic concurrency controller.

Continuously monitors single-GPU free VRAM and SM utilization on shared multi-tenant
servers so NodeAgent can:
1. Throttle active concurrency K_m(t) smoothly BEFORE co-resident training jobs trigger OOM.
2. Pause new dispatches if free VRAM falls below a critical safety floor.
3. Reclaim concurrency back up to max_concurrency once co-resident contention subsides.
4. Piggyback live GPU telemetry onto Coordinator heartbeats so global ERT and
   mid-run block rebalancing react immediately to shared-GPU interference.
"""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class SingleGPUReading:
    gpu_device: str
    free_gib: float
    total_gib: float
    util_pct: int


def probe_single_gpu(gpu_device: str) -> SingleGPUReading | None:
    """Query one NVIDIA GPU via `nvidia-smi`; returns None on CPU/non-NVIDIA hosts."""
    if not gpu_device or gpu_device.lower() in ("cpu", "none"):
        return None
    cmd = [
        "nvidia-smi",
        "-i",
        str(gpu_device),
        "--query-gpu=memory.free,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5)
        line = out.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            return None
        return SingleGPUReading(
            gpu_device=str(gpu_device),
            free_gib=float(parts[0]) / 1024.0,
            total_gib=float(parts[1]) / 1024.0,
            util_pct=int(float(parts[2])),
        )
    except Exception:
        return None


class GPUTelemetryController:
    """Hysteresis-based elastic concurrency controller driven by live GPU headroom."""

    def __init__(
        self,
        *,
        gpu_device: str,
        max_concurrency: int,
        min_concurrency: int = 1,
        reserve_vram_gib: float = 4.0,
        critical_vram_gib: float = 1.5,
        high_util_pct: int = 94,
        low_util_pct: int = 75,
        recovery_polls: int = 3,
        poll_interval_s: float = 3.0,
        probe_fn: Callable[[str], SingleGPUReading | None] | None = None,
    ) -> None:
        self.gpu_device = str(gpu_device)
        self.max_concurrency = max(1, int(max_concurrency))
        self.min_concurrency = max(1, min(self.max_concurrency, int(min_concurrency)))
        self.reserve_vram_gib = max(0.0, float(reserve_vram_gib))
        self.critical_vram_gib = max(0.0, min(self.reserve_vram_gib, float(critical_vram_gib)))
        self.high_util_pct = int(high_util_pct)
        self.low_util_pct = int(low_util_pct)
        self.recovery_polls = max(1, int(recovery_polls))
        self.poll_interval_s = max(0.2, float(poll_interval_s))
        self._probe_fn = probe_fn or probe_single_gpu

        self._lock = threading.Lock()
        self._target_concurrency = self.max_concurrency
        self._paused = False
        self._healthy_streak = 0
        self._last_reading: SingleGPUReading | None = None
        self._throttle_events = 0
        self._recovery_events = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def step_once(self) -> dict[str, Any]:
        """Run one synchronous probe + hysteresis control update (also callable in unit tests)."""
        reading = self._probe_fn(self.gpu_device)
        with self._lock:
            self._last_reading = reading
            if reading is None:
                return self._payload_locked()

            if reading.free_gib < self.critical_vram_gib:
                self._paused = True
                self._healthy_streak = 0
                if self._target_concurrency > self.min_concurrency:
                    self._target_concurrency = self.min_concurrency
                    self._throttle_events += 1
            elif reading.free_gib < self.reserve_vram_gib:
                self._paused = False
                self._healthy_streak = 0
                # Proportional headroom ceiling: avoids over-throttling a GPU with ample
                # soft headroom (e.g. 9 GiB free under 14 GiB reserve) all the way to K=1
                # across consecutive 1s polls, while still stepping straight down as VRAM nears critical.
                span = max(0.5, self.reserve_vram_gib - self.critical_vram_gib)
                ratio = max(0.0, min(1.0, (reading.free_gib - self.critical_vram_gib) / span))
                k_safe = max(
                    self.min_concurrency,
                    int(self.min_concurrency + (self.max_concurrency - self.min_concurrency) * ratio),
                )
                if self._target_concurrency > k_safe:
                    new_k = max(k_safe, self._target_concurrency // 2)
                    if new_k == self._target_concurrency:
                        new_k = max(k_safe, self._target_concurrency - 1)
                    self._target_concurrency = new_k
                    self._throttle_events += 1
            elif reading.util_pct >= self.high_util_pct and reading.free_gib < (self.reserve_vram_gib + 2.0):
                self._paused = False
                self._healthy_streak = 0
                if self._target_concurrency > self.min_concurrency:
                    self._target_concurrency = max(
                        self.min_concurrency, self._target_concurrency - 1
                    )
                    self._throttle_events += 1
            else:
                # Headroom is healthy; require consecutive healthy polls before scaling back up.
                if reading.free_gib >= (self.reserve_vram_gib + 1.5) and reading.util_pct <= self.low_util_pct:
                    self._paused = False
                    self._healthy_streak += 1
                    if (
                        self._healthy_streak >= self.recovery_polls
                        and self._target_concurrency < self.max_concurrency
                    ):
                        self._target_concurrency = min(
                            self.max_concurrency, self._target_concurrency + 1
                        )
                        self._healthy_streak = 0
                        self._recovery_events += 1
                elif reading.free_gib >= self.reserve_vram_gib:
                    self._paused = False
            return self._payload_locked()

    def _payload_locked(self) -> dict[str, Any]:
        r = self._last_reading
        return {
            "target_concurrency": self._target_concurrency,
            "max_concurrency": self.max_concurrency,
            "paused": self._paused,
            "gpu_free_gib": round(r.free_gib, 2) if r is not None else None,
            "gpu_total_gib": round(r.total_gib, 2) if r is not None else None,
            "gpu_util_pct": r.util_pct if r is not None else None,
            "throttle_events": self._throttle_events,
            "recovery_events": self._recovery_events,
        }

    def effective_target_concurrency(self) -> int:
        with self._lock:
            return 0 if self._paused else self._target_concurrency

    def telemetry_payload(self) -> dict[str, Any]:
        with self._lock:
            return self._payload_locked()

    def start(self) -> None:
        if self._thread is not None:
            return

        def _loop() -> None:
            self.step_once()
            while not self._stop.wait(self.poll_interval_s):
                self.step_once()

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
