"""Online closed-loop cost of sharing a fixed-shape inference lane.

Every real request in a batch of b is charged 1/b of that call. Summing the
charges over the batch gives exactly one, even when episodes interleave.
Only completed, observed leases enter this bounded estimator.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class BatchCurve:
    capacity: int
    stride: int
    service: float
    gap: float
    coarrival: float

    @property
    def step_s(self):
        return (self.gap + self.service) / self.stride

    def width(self, n):
        """Available real requests per call, conditional on one arrival."""
        return min(self.capacity, 1 + self.coarrival * (n - 1))

    def factor(self, n):
        # The client must simulate the action chunk and obtain a reply.
        # A single lane also needs n / width(n) fixed-shape service calls.
        return max(1.0, n * self.service / (self.width(n) * (self.gap + self.service)))

    def waste_rate(self, n):
        """Fraction of lane time serving unoccupied slots."""
        width = self.width(n)
        cycle = (self.gap + self.service) * self.factor(n)
        busy = n * self.service / (width * cycle)
        return busy * (1.0 - width / self.capacity)

    def trace(self):
        return {
            "capacity": self.capacity,
            "stride": self.stride,
            "service_s": self.service,
            "gap_s": self.gap,
            "coarrival": self.coarrival,
        }


class BatchHistory:
    def __init__(self):
        self.samples = deque(maxlen=32)
        self.shape = None

    def observe(self, result, peers):
        data = (result.get("metadata") or {}).get("robosched_service", {})
        try:
            n = int(data["queries"])
            cap, stride = int(data["width"]), int(data["stride"])
            cost = float(data["service_s"])
            equivalent = float(data["batch_equivalents"])
            sim = float(data["sim_s"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        if not (
            0 < n
            and 0 < cap
            and 0 < stride
            and math.isfinite(sim)
            and sim >= 0
            and math.isfinite(cost)
            and cost > 0
            and n / cap - 1e-8 <= equivalent <= n
            and equivalent > 0
        ):
            return
        if self.shape != (cap, stride):
            self.samples.clear()
            self.shape = (cap, stride)
        # The number of peers at completion approximates the active set during
        # a lease. A drain can overestimate coarrival, so cap the estimate.
        p = min(1.0, (n / equivalent - 1) / peers) if peers > 0 else None
        self.samples.append((cost, sim / n, p))

    def curve(self):
        if not self.samples:
            return None
        service, gap, phases = zip(*self.samples)
        return BatchCurve(
            *self.shape,
            median(service),
            median(gap),
            median([x for x in phases if x is not None] or [0.0]),
        )
