"""Capacity of identical, staggered closed-loop policy replicas.

All clients are repeatedly available after one common delay. Each call
lasts the same time regardless of occupancy. Times are integer ticks. See
docs/replica_schedule.md for the bounds, reachability reduction and limits.
"""
from __future__ import annotations

from collections import deque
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


def _graph(k, r, b, s, d, limit):
    """States are past request counts. Only reachable, maximally packed starts."""
    if d > limit:
        raise ValueError("Delay grid exceeds the state budget. Use replica_bounds")
    origin = (0,) * (d - 1)
    ids = {origin: 0}
    queue = deque([origin])
    edges = []
    while queue:
        a = queue.popleft()
        available = k - sum(a)
        used = sum((n + b - 1) // b for n in a[d-s:])
        for count in range(min(r - used, (available + b - 1) // b) + 1):
            x = min(available, count * b)
            target = (a + (x,))[1:]
            if target not in ids:
                if len(ids) >= limit:
                    raise ValueError("Replica state budget exceeded. Use replica_bounds")
                ids[target] = len(ids)
                queue.append(target)
            edges.append((ids[a], ids[target], x))
    return len(ids), edges


def _cycle(n, edges):
    """Karp maximum mean in two passes, then recover a tight cycle.

    A walk can begin anywhere. The graph is strongly connected and has a
    self-loop at the empty state. Use exact integer arithmetic throughout.
    """
    def advance(values):
        nxt = [-1] * n
        for u, v, reward in edges:
            nxt[v] = max(nxt[v], values[u] + reward)
        return nxt

    end = [0] * n
    for _ in range(n):
        end = advance(end)
    num = list(end)
    den = [n] * n
    prev = [0] * n
    for i in range(1, n):
        prev = advance(prev)
        for j in range(n):
            if (end[j] - prev[j]) * den[j] < num[j] * (n-i):
                num[j], den[j] = end[j] - prev[j], n-i
    mean = max(Fraction(x, y) for x, y in zip(num, den))
    p, q = mean.numerator, mean.denominator
    # Every reduced cycle has weight <= 0. An optimal cycle consists entirely
    # of tight edges in a longest-path potential.
    labels = [0] * n
    for _ in range(n-1):
        changed = False
        for u, v, reward in edges:
            z = labels[u] + reward * q - p
            if z > labels[v]:
                labels[v] = z
                changed = True
        if not changed:
            break
    incoming = [[] for _ in range(n)]
    outgoing = [0] * n
    for u, v, reward in edges:
        diff = labels[v] - labels[u] - reward * q + p
        if diff < 0:
            raise ArithmeticError("Uncertified replica capacity")
        if not diff:
            incoming[v].append((u, reward))
            outgoing[u] += 1
    # Delete sinks, then follow any remaining edges to a repeated vertex.
    queue = deque(i for i, k in enumerate(outgoing) if not k)
    while queue:
        for u, _ in incoming[queue.popleft()]:
            outgoing[u] -= 1
            if not outgoing[u]:
                queue.append(u)
    follow = {u: (v, w) for v, arcs in enumerate(incoming) if outgoing[v] for u, w in arcs}
    if not follow:
        raise ArithmeticError("No optimal replica cycle")
    node = next(iter(follow))
    seen, rewards = {}, []
    while node not in seen:
        seen[node] = len(rewards)
        node, reward = follow[node]
        rewards.append(reward)
    witness = rewards[seen[node]:]
    if mean != Fraction(sum(witness), len(witness)):
        raise ArithmeticError("Invalid tight cycle")
    return witness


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
    scale = gcd(service, d)
    n, edges = _graph(clients, replicas, width, service // scale, d // scale, state_limit)
    counts = _cycle(n, edges)
    starts = tuple((i * scale, min(x - j, width)) for i, x in enumerate(counts)
                   for j in range(0, x, width))
    result = ReplicaPeriod(*args, len(counts) * scale, starts, n)
    if not bound.lower <= result.rate <= bound.upper:
        raise ArithmeticError("Inconsistent replica rate")
    return result
