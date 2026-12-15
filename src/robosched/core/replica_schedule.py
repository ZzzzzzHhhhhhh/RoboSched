"""Capacity of identical, staggered closed-loop policy replicas.

All clients are repeatedly available after one common delay. Each call
lasts the same time regardless of occupancy. Times are integer ticks. See
docs/replica_schedule.md for the bounds, reachability reduction and limits.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd
from typing import Iterator

from .return_schedule import _dimensions, fastest_period


@dataclass(frozen=True)
class ReplicaBounds:
    lower: Fraction
    upper: Fraction
    saturation: int
    fixed_saturation: int


def replica_bounds(clients: int, replicas: int, width: int, service: int, gap: int) -> ReplicaBounds:
    """Constant-time rate bracket and minimum population for full utilization.

    Lower and upper coincide outside a band of fewer than one batch. Fixed
    saturation assumes worlds cannot move between otherwise equal replicas.
    """
    d, _ = _dimensions(width, service, gap)
    if any(type(n) is not int or n < 1 for n in (clients, replicas)):
        raise ValueError("Expected positive client and replica counts")
    m, remainder = divmod(replicas * d, service)
    first = min(clients, m * width)
    second = min(clients, (m+1) * width)
    lower = max(Fraction(first, d), Fraction(second * replicas, (m+1) * service))
    # Linear interpolation of min(K, nB) at integer counts of starts in a d window.
    upper = Fraction((service - remainder) * first + remainder * second, d * service)
    if m % replicas in (0, replicas - 1):
        upper = lower
    return ReplicaBounds(lower, upper, width * (m + bool(remainder)),
                         width * replicas * ((d + service - 1) // service))


def fixed_partition(clients: int, replicas: int, width: int, service: int, gap: int):
    """Optimal fixed assignment and its rate in the same homogeneous model.

    Spread requests up to the first service knee, concentrate the next
    partial batch on as few replicas as possible, then balance any excess.
    """
    bound = replica_bounds(clients, replicas, width, service, gap)
    first = width * ((service + gap) // service)
    if clients <= replicas * first or clients >= bound.fixed_saturation:
        base, rest = divmod(clients, replicas)
        counts = tuple(base + (j < rest) for j in range(replicas))
    else:
        extra = clients - replicas * first
        counts = tuple(first + min(width, max(0, extra - j * width)) for j in range(replicas))
    periods = [fastest_period(k, width, service, gap) for k in counts if k]
    return counts, sum(Fraction(p.requests, p.ticks) for p in periods)


@dataclass(frozen=True)
class ReplicaPeriod:
    clients: int
    replicas: int
    width: int
    service: int
    gap: int
    ticks: int
    starts: tuple[tuple[int, int], ...]  # local time, requests in this call
    states: int = 0

    @property
    def rate(self) -> Fraction:
        return Fraction(sum(n for _, n in self.starts), self.ticks)

    def batches(self, periods: int) -> Iterator[tuple[int, int, tuple[int, ...]]]:
        """Yield absolute time, replica and client IDs. Both rings span periods."""
        if type(periods) is not int or periods < 0:
            raise ValueError("Invalid period count")
        client = lane = 0
        for cycle in range(periods):
            for t, n in self.starts:
                yield (cycle * self.ticks + t, lane,
                       tuple((client + j) % self.clients for j in range(n)))
                client = (client + n) % self.clients
                lane = (lane + 1) % self.replicas


def fastest_replica_period(clients: int, replicas: int, width: int, service: int, gap: int,
                           *, state_limit: int = 2048) -> ReplicaPeriod:
    """Exact periodic request rate with an executable schedule in the ideal model.

    The state limit applies only in the unresolved partial-batch band. The
    graph can be exponential in reduced time resolution. For large inputs
    use replica_bounds instead of rounding timings inside a capacity claim.
    """
    if type(state_limit) is not int or state_limit < 1:
        raise ValueError("Expected a positive state budget")
    args = (clients, replicas, width, service, gap)
    bound = replica_bounds(*args)
    d = service + gap

    def spread(ticks, calls, requests):
        starts = tuple((i * ticks // calls, min(width, requests - i * width)) for i in range(calls))
        return ReplicaPeriod(*args, ticks, starts)

    if replicas == 1:
        period = fastest_period(clients, width, service, gap)
        starts = tuple((i * service, min(width, period.requests - width * i))
                       for i in range(period.calls))
        return ReplicaPeriod(*args, period.ticks, starts)
    if clients >= bound.saturation:
        return spread(service, replicas, width * replicas)
    calls = (clients + width - 1) // width
    if calls * service <= replicas * d:
        return spread(d, calls, clients)
    if bound.lower == bound.upper:
        # There are m full calls in the short pattern, or m+1 calls with
        # one partial call in the long pattern. Keep an integral period.
        if bound.lower == Fraction((calls-1)*width, d):
            return spread(d, calls-1, (calls-1)*width)
        length = calls * replicas // gcd(calls, replicas)
        starts = tuple((i * service // replicas, min(width, clients - (i % calls) * width))
                       for i in range(length))
        return ReplicaPeriod(*args, length * service // replicas, starts)
    from .replica_frontier import solve_band

    result = solve_band(*args, state_limit)
    if not bound.lower <= result.rate <= bound.upper:
        raise ArithmeticError("Inconsistent replica rate")
    return result
