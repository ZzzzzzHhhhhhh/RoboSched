"""When can a pool of warm workers absorb another identical set of episodes?

Zero extra time between episodes, a common service grid, externally given
initial release times. See docs/openings.md for the cuts, exchange proof
and limitations. No predicted length terminates a real episode.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable

from .calendar import _vector
from .chain_cost import _positive


@dataclass(frozen=True)
class Placement:
    owners: tuple[int, ...]
    requests: tuple[int, ...]
    displaced: int


def assign_eligible(
    base: Iterable[int],
    releases: Iterable[int],
    eligibility: Iterable[Iterable[int]],
    length: int,
    spacing: int,
) -> Placement:
    """Exact prefix-optimal assignment of equal jobs to eligible workers.

    Worker i has base[i] nonmigrating requests, its first one at releases[i]
    or later. Each new job appends length requests to one eligible worker.
    Unstarted jobs may be rerouted along alternating paths. A placement
    optimizes every deadline, regardless of batch width.
    """
    p, d = _positive(length), _positive(spacing)
    loads = list(_vector("base requests", base))
    k = len(loads)
    ready = _vector("release times", releases, k)
    # An edge i->j needs one job at i that can also use j. Keep ordered
    # witness sets so a search never scans all prior jobs.
    edges = [{} for _ in loads]
    options, owners = [], []
    moved = 0
    for job, ids in enumerate(eligibility):
        allowed = tuple(sorted(set(_vector("eligible workers", ids))))
        if not allowed or allowed[-1] >= k:
            raise ValueError("Every job needs at least one valid worker")
        options.append(allowed)
        parents = {i: (None, job) for i in allowed}
        todo = deque(allowed)
        while todo and len(parents) < k:
            node = todo.popleft()
            for other, witnesses in edges[node].items():
                if witnesses and other not in parents:
                    parents[other] = node, next(iter(witnesses))
                    todo.append(other)
        tip = min(parents, key=lambda i: (ready[i] + d*loads[i], parents[i][0] is not None, i))
        loads[tip] += p
        owners.append(-1)
        while tip is not None:
            old, choice = parents[tip]
            moved += int(old is not None)
            for other in options[choice]:
                if old is not None and old != other:
                    del edges[old][other][choice]
                if tip != other:
                    edges[tip].setdefault(other, {})[choice] = None
            owners[choice] = tip
            tip = old
    return Placement(tuple(owners), tuple(loads), moved)


@dataclass(frozen=True)
class Opening:
    capacity: int       # maximum additional jobs the warm workers can absorb
    extra: int          # minimum jobs that an additional worker must take
    latest: int | None  # None if unnecessary, negative if one opening cannot suffice


def opening_limit(
    loads: Iterable[int],
    jobs: int,
    length: int,
    width: int,
    spacing: int,
    ticks: int,
    *,
    occupied_tail: int = 0,
) -> Opening:
    """Latest useful setup for a cohort, assuming the global volume fits.

    All existing chains start ready. Only workers in loads can take these
    jobs without another setup. With ticks = h*spacing+a, other chains use
    occupied_tail seats of the last a ticks for their (h+1)-st requests.
    The caller must check existing chain lengths, including other chains,
    and the total volume across all work. See docs/openings.md.
    """
    n, p = _positive(jobs), _positive(length)
    b, d, t = _positive(width), _positive(spacing), _positive(ticks)
    h, a = divmod(t, d)
    if type(occupied_tail) is not int or not 0 <= occupied_tail <= a*b:
        raise ValueError("Invalid external occupancy of the last round")
    left = a*b - occupied_tail
    basic = bonus = total = 0
    for x in loads:
        if type(x) is not int or not 0 <= x <= h+1:
            raise ValueError("An existing chain already violates the horizon")
        total += x
        if x == h+1:
            left -= 1
        else:
            full, residual = divmod(h-x, p)
            basic += full
            bonus += int(residual == p-1)
    if left < 0 or total + n*p + occupied_tail*(h+1) > t*b:
        raise ValueError("Insufficient aggregate capacity for existing work and cohort")
    warm = basic + min(bonus, left)
    extra = max(0, n - warm)
    if not extra:
        return Opening(warm, 0, None)
    end = t-a if bonus >= left else t
    return Opening(warm, extra, end-1-(extra*p-1)*d)
