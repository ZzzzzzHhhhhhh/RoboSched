"""Diagnostics for one fixed-width policy replica with closed-loop clients.

An episode cannot issue its next request until the preceding action chunk
is simulated. The discrete model has homogeneous service times, a common
minimum spacing and unlimited resident worlds, all ready initially. Only
spacing=1 provides an unconditional bound on *calls* for the real server.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable


def _positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("Expected a positive integer")
    return n


def chain_slots(queries: Iterable[int], width: int, spacing: int = 1) -> int:
    """Exact optimum in the discrete model, counting idle slots too.

    Consecutive requests from one episode must be at least spacing slots
    apart. See docs/closed_loop.md for the proof and the model's limits.
    """
    _positive(width)
    _positive(spacing)
    total = longest = tied = 0
    for q in queries:
        total += _positive(q)
        if q > longest:
            longest, tied = q, 1
        elif q == longest:
            tied += 1
    if not total:
        return 0
    return max((total + width - 1) // width,
               (longest - 1) * spacing + (tied + width - 1) // width)


@dataclass(frozen=True)
class ServiceTime:
    """Mutually exclusive parts of a fresh, single-replica sweep, in seconds."""

    outer: float
    calls: int
    queries: int
    width: int
    before: float
    collect: float
    idle: float
    busy: float
    after: float
    empty_share: float

    @property
    def mean(self):
        return self.busy / self.calls

    @property
    def fill(self):
        return self.queries / (self.calls * self.width)

    @classmethod
    def measure(cls, *, origin, elapsed, outer, trace, calls, queries, width):
        """Require a complete nonoverlapping trace in one monotonic clock.

        The host timer includes interpreter startup outside the benchmark.
        Charge all such unlocated time to the outer residual, not to model
        loading. Only the measured pre-service part is named 'before'.
        """
        _positive(width)
        _positive(queries)
        if _positive(calls) != len(trace):
            raise ValueError("A complete per-call trace is required")
        if not (all(map(isfinite, (origin, elapsed, outer))) and 0 < elapsed <= outer + 0.02):
            raise ValueError("Invalid time budget")
        before = trace[0][1] - origin
        last = origin + before
        idle = busy = collect = empty = 0.0
        seen = 0
        for arrival, opened, begin, finish, n in trace:
            if not (origin <= arrival <= opened <= begin <= finish <= origin + elapsed + 1e-3
                    and last <= opened + 1e-7 and _positive(n) <= width):
                raise ValueError("Invalid service span or batch occupancy")
            seen += n
            idle += opened - last
            collect += begin - opened
            busy += finish - begin
            empty += (finish - begin) * (1 - n / width)
            last = finish
        if seen != queries:
            raise ValueError("Different request counts in trace and worker logs")
        return cls(outer, calls, seen, width, before, collect, idle, busy,
                   outer - (last - origin), empty)

    def savings(self, other):
        """Exact symmetric product decomposition. No causal claim is implied."""
        if (self.width, self.queries) != (other.width, other.queries):
            raise ValueError("Compare identical workloads and batch widths")
        return {
            "before_s": self.before - other.before,
            "collect_s": self.collect - other.collect,
            "idle_s": self.idle - other.idle,
            "calls_s": (self.calls - other.calls) * (self.mean + other.mean) / 2,
            "per_call_s": (self.mean - other.mean) * (self.calls + other.calls) / 2,
            "outside_s": self.after - other.after,
        }
