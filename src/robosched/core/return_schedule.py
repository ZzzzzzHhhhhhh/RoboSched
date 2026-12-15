"""Exact planning for equal-duration calls with one common return delay.

Times are integer ticks in any common unit. Neither return time nor service
time has to be an integer multiple of the other. All clients are ready at
time zero, with independent chains and no setup costs. See docs/return_schedule.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import chain, repeat
from typing import Iterable, Iterator


def _dimensions(width, service, gap):
    if any(type(v) is not int or v < 1 for v in (width, service)) or type(gap) is not int or gap < 0:
        raise ValueError("Use a positive width and service time, and a nonnegative return time, in ticks")
    separation = service + gap
    m = separation // service
    return separation, m


@dataclass(frozen=True)
class Period:
    requests: int
    ticks: int
    calls: int
    pause: int


def fastest_period(clients: int, width: int, service: int, gap: int) -> Period:
    """A max-throughput repeating pattern with arbitrary rotation of the initial client list.

    At each period take 'requests' consecutive entries in a circular list,
    grouped into 'calls' batches. Pause after the last call. Tie break in
    favor of fewer calls per request.
    """
    if type(clients) is not int or clients < 1:
        raise ValueError("Use a positive integer number of live clients")
    d, m = _dimensions(width, service, gap)
    short = min(clients, m * width)
    long = min(clients, (m + 1) * width)
    if short * (m + 1) * service >= long * d:
        frames = (short + width - 1) // width
        return Period(short, d, frames, d - frames * service)
    return Period(long, (m + 1) * service, m + 1, 0)


@dataclass(frozen=True)
class Schedule:
    demand: tuple[int, ...]
    width: int
    service: int
    gap: int
    ticks: int
    long_rounds: int
    short_rounds: int
    final_calls: int

    def batches(self) -> Iterator[tuple[int, tuple[int, ...]]]:
        """Construct optimal start times and zero-based episode indices lazily."""
        d, m = _dimensions(self.width, self.service, self.gap)
        rounds = chain(repeat((m + 1, (m + 1) * self.service), self.long_rounds),
                       repeat((m, d), self.short_rounds),
                       [(self.final_calls, self.final_calls * self.service)])
        remaining = {i: n for i, n in enumerate(self.demand)}
        start = 0
        for count, duration in rounds:
            row = sorted(remaining, key=lambda i: (-remaining[i], i))[:count*self.width]
            for j in range(0, len(row), self.width):
                group = tuple(row[j:j + self.width])
                yield start + j // self.width * self.service, group
                for i in group:
                    remaining[i] -= 1
                    if remaining[i] == 0:
                        del remaining[i]
            start += duration


def plan_returns(queries: Iterable[int], width: int, service: int, gap: int) -> Schedule:
    """Minimize the final reply time in the homogeneous, fixed-batch-cost model.

    Only enumerate the number of (m+1)-call rounds. For each count the
    prefix capacity inequalities give the best remaining short rounds and
    terminal calls. This routine is for analysis, never a stopping criterion.
    """
    d, m = _dimensions(width, service, gap)
    demand = tuple(queries)
    if any(type(n) is not int or n < 1 for n in demand):
        raise ValueError("Queries must be positive integers")
    if not demand:
        return Schedule(demand, width, service, gap, 0, 0, 0, 0)
    h, big = m * width, (m + 1) * width
    volume, most = sum(demand), max(demand)
    tied = demand.count(most)
    # V(q) = max(Q - q*big, sum of the largest big positive residuals).
    top = sorted(demand, reverse=True)[:big]
    residual = sum(top)
    best = None
    limit = max(most, (volume + big - 1) // big)
    if d == m * service or len(demand) <= h:
        limit = 0
    for q in range(limit + 1):
        elapsed = q * (m + 1) * service
        if best is not None and elapsed >= best[0]:
            break
        v = max(volume - q * big, residual)
        p = max(0, most - q - 1, (v + h - 1) // h - 1)
        last = max(0, v - p * h, tied if most == q + p + 1 else 0)
        calls = (last + width - 1) // width
        option = (elapsed + p * d + calls * service, q, p, calls)
        if best is None or option < best:
            best = option
        residual -= len(top)
        while top and top[-1] <= q + 1:
            top.pop()
    return Schedule(demand, width, service, gap, *best)
