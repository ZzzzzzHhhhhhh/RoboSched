"""Exact service on a batch grid with staggered simulator starts.

A client ready at r with q calls would issue at r, r+d, ..., r+(q-1)d
alone. Those dates are a relaxation of the closed-loop dependencies. With
a common minimum spacing d and fixed width the relaxation is tight at every
deadline, even though an arbitrary schedule of the relaxed calls is unsafe.
See docs/releases.md for the proof and limits of prospective use.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

from .calendar import _vector
from .chain_cost import _positive


def _changes(work, ready, spacing):
    """Group the solo request streams by phase. No per-request materialization."""
    events = defaultdict(Counter)
    for n, start in zip(work, ready):
        if n:
            rnd, phase = divmod(start, spacing)
            events[rnd][phase] += 1
            events[rnd+n][phase] -= 1
    return events


def _cuts(events, total, spacing, stop=None):
    """Potentially binding cuts at the ends of intervals with constant counts."""
    rounds = sorted(events)
    active = Counter()
    for rnd, nxt in zip(rounds, rounds[1:]):
        active.update(events[rnd])
        for key in events[rnd]:
            if not active[key]:
                del active[key]
        if not active:
            continue
        count = sum(active.values())
        later = total
        for phase in sorted(active):
            t = spacing*rnd + phase
            span = nxt-rnd-1
            if stop is not None:
                span = min(span, (stop-t)//spacing)
            if span >= 0:
                yield t, later
            if span > 0:
                yield t + spacing*span, later - count*span
            later -= active[phase]
        total -= count*(nxt-rnd)


@dataclass(frozen=True)
class Deadline:
    """Number of ticks required and one suffix explaining the bound."""

    ticks: int
    start: int
    remaining: int


@dataclass(frozen=True)
class Admission:
    """The latest feasible first start of an extra chain and a limiting cut."""

    latest: int
    start: int
    spare: int


class ReleaseGrid:
    """A batch every tick starting at zero. Units include idle ticks.

    Jobs on the same simulator can be concatenated if their transition has
    the normal return time. Each provided chain has its own first-ready tick.
    A zero count leaves that simulator empty. width and spacing are positive.
    """

    def __init__(self, requests: Iterable[int], width: int, spacing: int = 1,
                 *, releases: Iterable[int] | None = None):
        self.width = _positive(width)
        self.spacing = _positive(spacing)
        self.requests = _vector("request counts", requests)
        k = len(self.requests)
        self.releases = (0,)*k if releases is None else _vector("release times", releases, k)
        self.total = sum(self.requests)
        self._events = _changes(self.requests, self.releases, self.spacing)

    def finish(self) -> Deadline:
        """Minimal completion horizon and the critical set of solo-ready dates."""
        best = Deadline(0, 0, 0)
        for t, rest in _cuts(self._events, self.total, self.spacing):
            need = t + (rest+self.width-1)//self.width
            if need > best.ticks:
                best = Deadline(need, t, rest)
        return best

    def _slacks(self, ticks):
        if type(ticks) is not int or ticks < 0:
            raise ValueError("A deadline must be a nonnegative integer")
        # All solo dates at or beyond the deadline are unavoidably late.
        late = sum(max(0, q - max(0, (ticks-r+self.spacing-1)//self.spacing))
                   for r, q in zip(self.releases, self.requests))
        yield ticks, -late
        for t, rest in _cuts(self._events, self.total, self.spacing, ticks-1):
            yield t, self.width*(ticks-t)-rest

    def missed(self, ticks: int) -> int:
        """Fewest unfinished requests at the end of the given prefix."""
        return -min(value for _, value in self._slacks(ticks))

    def admit(self, requests: int, ticks: int, *, budget: int = 0) -> Admission | None:
        """Latest release of an additional chain allowing at most budget misses.

        Return None if even an immediate opening fails. A budget covering
        the entire extra chain makes its latest start unbounded, so callers
        must ask to serve at least one of the additional requests.
        """
        n = _positive(requests)
        if type(budget) is not int or not 0 <= budget < n:
            raise ValueError("A nonnegative budget smaller than the chain is required")
        limit = None
        for t, slack in self._slacks(ticks):
            spare = slack + budget
            if spare < 0:
                return None
            if spare < n:
                latest = t-1 - (n-spare-1)*self.spacing
                if latest < 0:
                    return None
                if limit is None or latest < limit.latest:
                    limit = Admission(latest, t, spare)
        return limit


def latest_opening(warm: Iterable[int], additional: int, width: int,
                   spacing: int, ticks: int) -> int | None:
    """Linear-time special case. All other chains are ready at tick zero."""
    q = _positive(additional)
    b, d = _positive(width), _positive(spacing)
    if type(ticks) is not int or ticks < 0:
        raise ValueError("Invalid tick count")
    h, tail = divmod(ticks, d)
    total, longest = q, q
    tied = 0
    for x in warm:
        if type(x) is not int or x < 0:
            raise ValueError("Expected nonnegative integer counts")
        total += x
        longest = max(longest, x)
        tied += int(x == h+1)
    if total > b*ticks or longest > h+1 or tied + int(q == h+1) > b*tail:
        return None
    # Every h+1-call chain must finish in the last partial round. If the
    # warm chains alone exhaust it, the new one must finish a round earlier.
    return ticks - 1 - (q-1)*d - (tail if tied == b*tail else 0)

