"""Finite episodes sharing a limited number of reusable simulation slots.

Assume one common return calendar and no extra cost for a job boundary.
All slots are initially available. Jobs cannot migrate once started. An
assignment concatenates each slot's jobs into one chain. See docs/slots.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import accumulate
from math import gcd
from typing import Iterable

from .calendar import Opportunity, _check_calendar, _vector


def _positive(x):
    if type(x) is not int or x <= 0:
        raise ValueError("Expected a positive integer")
    return x


def _jobs(queries):
    data = tuple(_positive(q) for q in queries)
    if not data:
        raise ValueError("Supply at least one job")
    return data


def slot_ranks(calendar: Iterable[Opportunity], workers: int) -> tuple[int, ...]:
    """Maximal seat counts for each number of unrestricted chains from 0 to K."""
    free = list(range(_positive(workers)))
    future = []
    counts = [0] * workers
    slots = tuple(calendar)
    _check_calendar(slots)
    last = 0
    for slot in slots:
        if slot.reusable < last:
            raise ValueError("Rank calculation requires ordered returns")
        last = slot.reusable
        while future and future[0][0] <= slot.start:
            heappush(free, heappop(future)[1])
        for _ in range(min(slot.width, len(free))):
            label = heappop(free)
            counts[label] += 1
            heappush(future, (slot.reusable, label))
    return tuple(accumulate(counts, initial=0))


def _ranks(values):
    data = _vector("slot ranks", values)
    if len(data) < 2 or data[0] or data[-2] > data[-1] or any(
            2*b < a+c for a, b, c in zip(data, data[1:], data[2:])):
        raise ValueError("Ranks must be increasing and concave, starting at zero")
    return data


@dataclass(frozen=True)
class Cut:
    requests: int
    missed: int
    bottleneck: int


def _cut(prefix, ranks):
    k = max(range(len(ranks)), key=lambda i: prefix[i] - ranks[i])
    debt = prefix[k] - ranks[k]
    return Cut(prefix[-1] - debt, debt, k)


def slot_capacity(loads: Iterable[int], ranks: Iterable[int]) -> Cut:
    """Exact requests served for fixed chain totals, including unused slots."""
    r = _ranks(ranks)
    work = sorted(_vector("slot loads", loads, len(r)-1), reverse=True)
    return _cut(tuple(accumulate(work, initial=0)), r)


def uniform_capacity(jobs: int, length: int, ranks: Iterable[int]) -> Cut:
    """Exact for equal finite jobs. Only two nontrivial cuts can bind."""
    r = _ranks(ranks)
    n, p, k = _positive(jobs), _positive(length), len(r)-1
    quotient, extra = divmod(n, k)
    cuts = [(0, 0), (extra*p*(quotient+1)-r[extra], extra), (n*p-r[k], k)]
    loss, tight = max(cuts, key=lambda v: v[0])
    return Cut(n*p-loss, loss, tight)


def least_workers(jobs: int, length: int, ranks: Iterable[int]) -> int | None:
    """Smallest represented population completing all equal jobs by this deadline."""
    r = _ranks(ranks)
    if uniform_capacity(jobs, length, r).missed:
        return None
    low, high = 1, min(len(r)-1, jobs)
    while low < high:
        center = (low+high)//2
        each, extra = divmod(jobs, center)
        if r[center] >= jobs*length and r[extra] >= extra*length*(each+1):
            high = center
        else:
            low = center+1
    return low


def _floor(demand, k):
    # Relax indivisible placement but require that the largest i jobs fit
    # inside the heaviest i loads. Preserve the natural integral work unit.
    unit = gcd(*demand)
    q = [x//unit for x in demand]
    left = sum(q)
    heavy = []
    while len(heavy) < min(k, len(q)) and q[len(heavy)] > left//(k-len(heavy)):
        x = q[len(heavy)]
        heavy.append(x)
        left -= x
    n = k-len(heavy)
    base, extra = divmod(left, n)
    loads = heavy + [base+1]*extra + [base]*(n-extra)
    prefix = list(accumulate((x*unit for x in loads), initial=0))
    # Some i bins have at least this many jobs. Even the shortest such
    # subset must fit inside the heaviest i bins.
    small = list(accumulate(reversed(demand), initial=0))
    m, r = divmod(len(demand), k)
    return tuple(max(value, small[i*m+min(i, r)]) for i, value in enumerate(prefix))


def load_floor(queries: Iterable[int], workers: int) -> tuple[int, ...]:
    """Lower bounds on all sorted load prefixes of any indivisible placement."""
    return _floor(sorted(_jobs(queries), reverse=True), _positive(workers))


@dataclass(frozen=True)
class Placement:
    jobs: tuple[tuple[int, ...], ...]
    loads: tuple[int, ...]
    prefix_floor: tuple[int, ...]
    max_loss: int

    def interval(self, ranks):
        """Executable count and optimistic upper bound on the best assignment."""
        r = _ranks(ranks)
        return slot_capacity(self.loads, r), _cut(self.prefix_floor, r)


def pack_slots(queries: Iterable[int], workers: int) -> Placement:
    """Longest job first. Certify its prefix loss for *every* ordered calendar."""
    q, k = _jobs(queries), _positive(workers)
    order = sorted(range(len(q)), key=lambda i: -q[i])
    groups = [[] for _ in range(k)]
    heap = [(0, i) for i in range(k)]
    heapify(heap)
    for i in order:
        load, w = heappop(heap)
        groups[w].append(i)
        heappush(heap, (load+q[i], w))
    loads = tuple(sum(q[i] for i in items) for items in groups)
    prefix = tuple(accumulate(sorted(loads, reverse=True), initial=0))
    floor = _floor([q[i] for i in order], k)
    loss = max(x-y for x, y in zip(prefix, floor))
    return Placement(tuple(tuple(row) for row in groups), loads, floor, loss)

