"""Assign requests to an externally supplied calendar of batch starts.

A start can be followed by a different batch width, delay, or idle gap.
The sole ordering assumption is that later starts become reusable no
earlier. Longest remaining demand first maximizes the number of requests
served at *every* prefix when lengths are known. Predictions only rank
eligible work and never determine when to stop. See docs/calendar.md.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Opportunity:
    start: int
    width: int
    reusable: int


@dataclass(frozen=True)
class Assignment:
    selected: tuple[tuple[int, ...], ...]
    unserved: tuple[int, ...]
    forecast_error: int
    return_penalty: int

    @property
    def completed_requests(self) -> int:
        return sum(map(len, self.selected))

    @property
    def prefix_loss_bound(self) -> int:
        """Upper bound on missed requests vs an oracle with nominal returns."""
        return min(sum(self.unserved), self.forecast_error + self.return_penalty)


def _vector(name, values, size=None):
    data = tuple(values)
    if ((size is not None and len(data) != size)
            or any(type(x) is not int or x < 0 for x in data)):
        raise ValueError(f"Invalid {name}")
    return data


def _check_calendar(slots):
    previous = -1
    for s in slots:
        if (not isinstance(s, Opportunity)
                or any(type(v) is not int for v in (s.start, s.width, s.reusable))
                or s.start < previous or s.width < 1 or s.reusable <= s.start):
            raise ValueError("Invalid opportunity or decreasing start time")
        previous = s.start


def lower_envelope(slots: Sequence[Opportunity]) -> tuple[Opportunity, ...]:
    """Latest non-overtaking reusable times no later than the supplied ones."""
    _check_calendar(slots)
    result = []
    for s in reversed(slots):
        floor = min(s.reusable, result[-1].reusable) if result else s.reusable
        result.append(Opportunity(s.start, s.width, floor))
    return tuple(reversed(result))


def remaining(estimate: int, served: int) -> int:
    """Truncation at zero applies to the priority only."""
    return max(0, estimate - served)


def assign_calendar(
    demands: Iterable[int],
    calendar: Iterable[Opportunity],
    *,
    releases: Iterable[int] | None = None,
    forecasts: Iterable[int] | None = None,
    delays: Sequence[Sequence[int]] | None = None,
) -> Assignment:
    """Schedule a finite prefix. Times have one common user-defined integer unit.

    For client i, delays[i][j] is its extra wait after its j-th request
    (zero-based, omitting the last one). A later batch overtaking an
    earlier one is allowed and charged against the lower envelope. No
    future start, delay, or true remaining length is used to rank work.
    """
    q = _vector("request counts", demands)
    estimates = q if forecasts is None else _vector("forecasts", forecasts, len(q))
    release = (0,) * len(q) if releases is None else _vector("releases", releases, len(q))
    if delays is not None:
        if len(delays) != len(q):
            raise ValueError("Wrong number of delay traces")
        delays = tuple(_vector("delays", row, max(0, n-1)) for n, row in zip(q, delays))
    slots = tuple(calendar)
    lower = lower_envelope(slots)
    starts = tuple(s.start for s in slots)
    # The two queues contain at most one entry per unfinished client.
    waiting = [(t, i) for i, t in enumerate(release) if q[i]]
    heapify(waiting)
    ready: list[tuple[int, int, int]] = []
    sent = [0] * len(q)
    lost = 0
    selected = []
    for k, slot in enumerate(slots):
        while waiting and waiting[0][0] <= slot.start:
            t, i = heappop(waiting)
            heappush(ready, (-remaining(estimates[i], sent[i]), t, i))
        batch = []
        for _ in range(min(slot.width, len(ready))):
            _, _, i = heappop(ready)
            batch.append(i)
            sent[i] += 1
            if sent[i] == q[i]:
                continue
            back = slot.reusable + (delays[i][sent[i]-1] if delays is not None else 0)
            heappush(waiting, (back, i))
            # A release delay can invalidate only those future uses of i
            # whose starts lie in [nominal, actual). Greedy interval packing
            # counts at most this many. It never changes the dispatch order.
            bound = remaining(estimates[i], sent[i])
            if bound and lower[k].reusable < back:
                ix = bisect_left(starts, lower[k].reusable, k+1)
                while bound and ix < len(starts) and starts[ix] < back:
                    lost += 1
                    bound -= 1
                    ix = bisect_left(starts, lower[ix].reusable, ix+1)
        selected.append(tuple(batch))
    return Assignment(tuple(selected), tuple(n-v for n, v in zip(q, sent)),
                      sum(abs(x-y) for x, y in zip(q, estimates)), lost)
