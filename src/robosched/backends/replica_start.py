"""Opt-in overlap of independent Kit replica startups with a VRAM budget."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

from robosched.runtime.telemetry import probe_single_gpu


def startup_width(device, count, peak_gib):
    """User-supplied *peak per replica*, including transient checkpoint copies."""
    if count < 2 or peak_gib <= 0 or not math.isfinite(peak_gib):
        return 1
    reading = probe_single_gpu(device)
    if reading is None or not math.isfinite(reading.free_gib) or reading.util_pct > 5:
        return 1
    # Leave space for the simulator and device runtime. Budget *all* instances,
    # including a possible last sequential batch. Never increase replica count.
    reserve = max(4.0, 0.15 * reading.total_gib)
    return min(2, count) if reading.free_gib >= count * peak_gib + reserve else 1


def startup_pool(pool_type):
    """Preserve Kit's contracts, timeout, healthcheck and teardown paths."""
    peak = os.environ.get("ROBOSCHED_REPLICA_START_PEAK_GIB")
    if not peak or not hasattr(pool_type, "_launch_replicas"):
        return pool_type
    budget = float(peak)

    class BudgetedPool(pool_type):
        def _launch_replicas(self, contexts, ready_timeout_s, *, shared_deadline):
            launch = super()._launch_replicas
            width = 1
            if (
                len(self.gpu_devices) == 1
                and self.cuda_mps is None
                and hasattr(self.adapter, "_replica_lock")
                and not self.processes
            ):
                width = startup_width(self.gpu_devices[0], len(contexts), budget)
            print(
                f"[robosched] startup width={width} replicas={len(contexts)}",
                flush=True,
            )
            if width == 1:
                return launch(
                    contexts, ready_timeout_s, shared_deadline=shared_deadline
                )
            deadline = time.monotonic() + ready_timeout_s

            def start(context):
                left = (
                    deadline - time.monotonic() if shared_deadline else ready_timeout_s
                )
                if left <= 0:
                    raise TimeoutError("Replica startup deadline expired")
                launch([context], left, shared_deadline=shared_deadline)

            # Join all starts before allowing Kit to clean up on any exception.
            with ThreadPoolExecutor(max_workers=width) as executor:
                list(executor.map(start, contexts))

    return BudgetedPool
