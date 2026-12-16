"""Jointly open dedicated simulator copies on a regular batch calendar.

A family has zero or more resident workers with their own unfinished work,
and a count of as-yet unassigned equal-length jobs. Lengths may differ
between families. A cold worker becomes ready after one common setup delay
and stays with that family. See docs/family_setup.md for the two tail cuts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .calendar import _vector
from .chain_cost import _positive


@dataclass(frozen=True)
class Family:
    owners: tuple[int, ...]
    jobs: int
    length: int

    def __post_init__(self):
        object.__setattr__(self, "owners", _vector("unfinished work", self.owners))
        _vector("job count", (self.jobs,))
        _positive(self.length)

    @property
    def volume(self):
        return sum(self.owners) + self.jobs * self.length


@dataclass(frozen=True)
class SetupPlan:
    ticks: int
    # Counts include the original load. Order within a family is the input
    # order for residents, followed by the newly opened workers.
    resident: tuple[tuple[int, ...], ...]
    opened: tuple[tuple[int, ...], ...]

    @property
    def counts(self):
        return tuple(map(len, self.opened))

    @property
    def copies(self):
        return sum(self.counts)


def _early(group, positions):
    """Most solo requests strictly before a cut reached by residents only."""
    used = full = 0
    residuals = []
    for x in group.owners:
        used += min(x, positions)
        n, tail = divmod(max(0, positions - x), group.length)
        full += n
        residuals.append(tail)
    left = max(0, group.jobs - full)
    return used + (group.jobs - left) * group.length + sum(sorted(residuals, reverse=True)[:left])


def _modes(group, warm, cold, order, budget):
    """Nondominated (new copies, all terminal requests, later requests)."""
    basic = bonus = forced = 0
    p = group.length
    for x in group.owners:
        if x > warm:
            return
        if x == warm:
            forced += 1
        else:
            base, rem = divmod(warm - 1 - x, p)
            basic += base
            bonus += int(rem == p - 1)
    b = max(0, cold - 1) // p
    v = cold // p - b
    deficit = group.jobs - basic
    first = max(0, deficit - bonus)
    if first:
        if not (b + v):
            return
        first = (first + b + v - 1) // (b + v)
    # A new copy must be used. Keep a larger count only when it can help.
    last = min(budget, group.jobs) if cold >= p else 0
    previous = None
    for copies in range(first, last + 1):
        extra = max(0, deficit - copies*b)
        if order > 0:  # resident terminates later
            later = forced + max(0, extra - copies*v)
        elif order < 0:
            later = max(0, extra - bonus)
        else:
            later = 0
        pair = forced + extra, later
        if pair != previous:
            yield copies, *pair
        previous = pair
        if not extra or (not b and (order <= 0 or later == forced)):
            break


def _choose(families, warm, cold, order, cap, late, budget):
    # For a fixed opening count and later occupancy only the smallest total
    # terminal occupancy matters. Store links instead of full assignments.
    states = {(0, 0): (0, None)}
    for group in families:
        next_states = {}
        options = tuple(_modes(group, warm, cold, order, budget))
        for (spent, used), (load, parent) in states.items():
            for new, both, last in options:
                if spent + new > budget:
                    break
                if load + both > cap or used + last > late:
                    continue
                key = spent + new, used + last
                old = next_states.get(key)
                if old is None or old[0] > load + both:
                    next_states[key] = load + both, (parent, new)
        if not next_states:
            return None
        states = next_states
    key = min(states, key=lambda k: (k[0], states[k][0], k[1]))
    _, link = states[key]
    counts = []
    while link is not None:
        link, new = link
        counts.append(new)
    return counts[::-1]


def _place(group, copies, setup, spacing):
    """Select the first n job positions without expanding long runs."""
    n, p, owners = group.jobs, group.length, group.owners
    if not n:
        return owners, ()
    starts = [x * spacing for x in owners] + [setup] * copies
    step = p * spacing

    def before(t, start):
        return max(0, (t - start + step - 1) // step)

    lo = min(starts)
    hi = lo + n * step
    while lo + 1 < hi:
        mid = (hi + lo) // 2
        if sum(before(mid, s) for s in starts) < n:
            lo = mid
        else:
            hi = mid
    filled = [before(lo, s) for s in starts]
    left = n - sum(filled)
    for i, s in enumerate(starts):
        if left and s + filled[i]*step == lo:
            filled[i] += 1
            left -= 1
    return (tuple(x + k*p for x, k in zip(owners, filled)),
            tuple(k*p for k in filled[len(owners):]))


def _inputs(families, width, spacing, setup, budget):
    _positive(width)
    _positive(spacing)
    _vector("setup or budget", (setup, budget))
    groups = tuple(families)
    if any(not isinstance(g, Family) for g in groups):
        raise ValueError("Expected Family entries")
    return groups


def _plan(groups, width, d, setup, budget, ticks):
    volume = sum(g.volume for g in groups)
    if volume > width * ticks:
        return None
    if not volume:
        empty = ((),) * len(groups)
        return SetupPlan(ticks, tuple(g.owners for g in groups), empty)
    # Before and at the cold release only the original chains can supply
    # service. These two cuts are independent of the allocation of copies.
    for t in sorted({setup - setup % d, setup}):
        if 0 < t < ticks:
            early = sum(_early(g, (t + d - 1) // d) for g in groups)
            if volume - early > width * (ticks - t):
                return None
    warm = (ticks - 1) // d + 1
    cold = max(0, (ticks - setup - 1) // d + 1)
    u = (warm - 1) * d
    v = setup + (cold - 1) * d if cold else u
    counts = _choose(groups, warm, cold, u - v, (ticks - min(u, v)) * width,
                     (ticks - max(u, v)) * width, budget)
    if counts is None:
        return None
    assigned = [_place(g, n, setup, d) for g, n in zip(groups, counts)]
    return SetupPlan(ticks, tuple(a for a, _ in assigned), tuple(b for _, b in assigned))


def plan_setups(families: Iterable[Family], width: int, spacing: int, *,
                setup: int, budget: int, ticks: int) -> SetupPlan | None:
    """Minimum new copies meeting the common deadline, or None if impossible."""
    groups = _inputs(families, width, spacing, setup, budget)
    _vector("deadline", (ticks,))
    return _plan(groups, width, spacing, setup, budget, ticks)


def fastest_setups(families: Iterable[Family], width: int, spacing: int, *,
                   setup: int, budget: int) -> SetupPlan | None:
    """Minimize completion time, then new copies, at fixed batch width."""
    groups = _inputs(families, width, spacing, setup, budget)
    if sum(g.jobs > 0 and not g.owners for g in groups) > budget:
        return None
    total = sum(g.volume for g in groups)
    if not total:
        return _plan(groups, width, spacing, setup, budget, 0)
    lo = (total - 1) // width
    hi = setup + (total - 1) * spacing + 1
    while lo + 1 < hi:
        t = (lo + hi) // 2
        if _plan(groups, width, spacing, setup, budget, t) is None:
            lo = t
        else:
            hi = t
    return _plan(groups, width, spacing, setup, budget, hi)
