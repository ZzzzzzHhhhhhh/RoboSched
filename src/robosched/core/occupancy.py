"""Estimate the population required to keep one fixed-width lane occupied.

Measure *whole* missed batch starts. A simulator that returns just after the
next launch is unavailable for that entire call. Use per-request observations
within the same episode, then charge setup separately at episode boundaries.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil, isfinite


def missed_starts(gap, service):
    """Consecutive identical service calls starting at completion of this one."""
    if not (isfinite(gap) and gap >= 0 and isfinite(service) and service > 0):
        raise ValueError("Expected a finite non-negative gap and positive service duration")
    # Saturate gaps from stalled workers. The controller has at most 64 slots.
    return ceil(min(64.0, gap / service))


@dataclass(frozen=True)
class ReturnSample:
    width: int
    stride: int
    queries: int
    missed: int
    setup_slots: float
    batch_share: float

    @classmethod
    def parse(cls, metadata):
        """Skip incompatible or absent telemetry. The policy lease stays valid."""
        try:
            s = metadata["robosched_service"]
            sim = metadata["robosched_sim"]
            width, stride, n = s["width"], s["stride"], s["queries"]
            missed = s["missed_starts"]
            setup = (sim["reset_s"], sim["build_s"], s["settle_s"])
            if (not all(type(v) is int and 1 <= v <= 10**7 for v in (width, stride, n))
                    or type(missed) is not int or not 0 <= missed <= 64 * (n - 1)
                    or type(s["gap_count"]) is not int or s["gap_count"] != n-1 or n < 2
                    or any(type(x) not in (float, int) or not isfinite(x) or x < 0
                           for x in (*setup, s["service_s"], s["batch_equivalents"]))
                    or not (0 < s["service_s"] < 3600)
                    or not n / width - 1e-8 <= s["batch_equivalents"] <= n):
                return None
            return cls(width, stride, n, missed, min(64., sum(setup) / s["service_s"]),
                       float(s["batch_equivalents"]))
        except (TypeError, ValueError, OverflowError, KeyError):
            return None


class Occupancy:
    """Limit future admissions. Never revoke, preempt or relabel a live lease."""

    def __init__(self):
        self.recent = deque(maxlen=32)
        self.shape = None

    def observe(self, metadata, checkpoint):
        sample = ReturnSample.parse(metadata)
        if sample is None:
            return
        signature = checkpoint, sample.width, sample.stride
        if signature != self.shape:
            self.recent.clear()
            self.shape = signature
        self.recent.append(sample)

    def target(self, checkpoint, maximum, pending):
        """An estimate in workers, bounded by the node's actual configured K.

        Each request holds a worker for the service call and for the starts
        it misses. Estimate the final return from non-terminal gaps, with
        amortized setup added once per episode. Do not suppress the final
        wave, or reduce width when achieved batches are already underfilled.
        """
        fallback = dict(admit=maximum, admission_source="ceiling")
        if not self.recent or self.shape[0] != checkpoint:
            return fallback
        width = self.shape[1]
        if len(self.recent) < max(4, width):
            return fallback
        queries = sum(v.queries for v in self.recent)
        missed = sum(v.missed for v in self.recent) / (queries - len(self.recent))
        setup = sum(v.setup_slots for v in self.recent) / queries
        fill = queries / (width * sum(v.batch_share for v in self.recent))
        estimate = max(1, ceil(width * (1 + missed + setup)))
        if pending <= maximum:
            target, reason = maximum, "drain"
        elif fill < 0.90:
            target, reason = maximum, "underfill"
        else:
            target, reason = min(maximum, estimate), "return"
        return dict(admit=target, admission_source=reason, occupancy_estimate=estimate,
                    missed_per_return=missed, setup_per_query=setup, observed_fill=fill)
