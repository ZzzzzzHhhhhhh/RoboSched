"""Exact timing trade-offs for a partial last group of returning requests.

A full group contains B worlds. At most one smaller group is needed. Decisions
are made only when a partial call could start before any full call. See
docs/replica_frontier.md for the dominance argument and limitations.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd

from .replica_schedule import ReplicaBounds, ReplicaPeriod, fastest_replica_period, replica_bounds


@dataclass(frozen=True)
class Mix:
    """A periodic calendar independent of B and of the last group's size.

    A true flag denotes B requests, a false flag denotes the residual group.
    """
    ticks: int
    starts: tuple[tuple[int, bool], ...]

    @property
    def full(self) -> int:
        return sum(full for _, full in self.starts)

    @property
    def partial(self) -> int:
        return len(self.starts) - self.full

    def value(self, fraction: Fraction) -> Fraction:
        return (self.full + self.partial * fraction) / self.ticks


@dataclass(frozen=True)
class ReplicaFrontier:
    replicas: int
    service: int
    gap: int
    full_groups: int
    patterns: tuple[Mix, ...]
    switches: tuple[Fraction, ...]
    states: int
    decisions: int

    def plan(self, width: int, extra: int, *, keep_busy: bool = False) -> ReplicaPeriod:
        """Exact best pattern for K = full_groups * width + extra, 0 < extra < width."""
        if type(width) is not int or type(extra) is not int or not 0 < extra < width:
            raise ValueError("Expected an integer partial group smaller than the width")
        point = Fraction(extra, width)
        index = -1 if keep_busy else sum(point > threshold for threshold in self.switches)
        pattern = self.patterns[index]
        return ReplicaPeriod(self.full_groups * width + extra, self.replicas, width,
                             self.service, self.gap, pattern.ticks,
                             tuple((t, width if full else extra) for t, full in pattern.starts),
                             self.states)


def _busy(r: int, s: int, d: int, groups: int) -> Mix:
    """Best calendar with every replica in uninterrupted service after warmup."""
    def division(q):
        h = (q*d + s-1) // s
        return Fraction(groups-h, r-q), r-q, groups-h

    _, lanes, tail = max(division(q) for q in range(r))
    periods = tail // gcd(tail, lanes)
    calls = [(i*s // lanes, (i+1) % tail != 0) for i in range(lanes * periods)]
    calls.extend((i*s // (r-lanes), True) for i in range((r-lanes) * periods))
    return Mix(s * periods, tuple(sorted(calls)))


def _ends(r, s, d, m):
    return (Mix(d, tuple((i*d // m, True) for i in range(m))), _busy(r, s, d, m+1))


@dataclass(frozen=True)
class _Arc:
    source: int
    target: int
    ticks: int
    full: int
    partial: int
    starts: tuple[tuple[int, bool], ...]


def _decisions(r, s, d, m, limit):
    """Enumerate normalized residual times and contract forced full starts."""
    if m + 1 > limit:
        raise ValueError("Group count exceeds the replica state budget. Use replica_bounds")
    root = ((0,) * r, (0,) * m, 0)
    ids = {root: 0}
    states = [root]
    edges = []

    def shift(values, dt):
        return tuple(max(0, v - dt) for v in values)

    for machine, groups, small in states:
        successors = []
        for full in ((True, False) if groups[0] else (True,)):
            wait = groups[0] if full else 0
            a = machine[1:] + (wait + s,)
            b = groups[1:] + (wait + d,) if full else groups
            c = small if full else d
            # Align the next origin to the earliest feasible call.
            dt = max(wait, a[0], min(b[0], c))
            nxt = (shift(a, dt), shift(b, dt), max(0, c-dt))
            if nxt not in ids:
                if len(states) >= limit:
                    raise ValueError("Replica state budget exceeded. Use replica_bounds")
                ids[nxt] = len(states)
                states.append(nxt)
            successors.append((ids[nxt], dt, wait, full))
        edges.append(successors)
    choices = {i: j for j, i in enumerate(i for i, adj in enumerate(edges) if len(adj) > 1)}
    arcs = []
    for source, u in choices.items():
        for target, dt, wait, full in edges[source]:
            starts = [(wait, full)]
            while target not in choices:
                if len(starts) > len(states):
                    raise ArithmeticError("A forced full-only path never returned to a choice")
                target, elapsed, offset, _ = edges[target][0]
                starts.append((dt + offset, True))
                dt += elapsed
            if dt <= 0:
                raise ArithmeticError("Nonpositive time between decisions")
            arcs.append(_Arc(u, choices[target], dt, len(starts) - int(not full),
                             int(not full), tuple(starts)))
    if not choices:
        raise ArithmeticError("No partial-batch decision in a strict interior band")
    return len(states), len(choices), arcs


def _improvement(n, edges, width, extra, threshold):
    """Find a cycle above the target, or certify an upper bound by distances."""
    p, q = threshold.numerator, threshold.denominator
    weights = [(a.full * width + a.partial * extra) * q - a.ticks * p for a in edges]
    prev = [-1] * n
    label = [0] * n
    for _ in range(n):
        changed = False
        for i, a in enumerate(edges):
            x = label[a.source] + weights[i]
            if x > label[a.target]:
                label[a.target] = x
                prev[a.target] = i
                changed = True
        if not changed:
            return None
        # A predecessor cycle is a direct witness. Look for the best one
        # encountered in this sweep before doing more relaxations.
        seen = [-1] * n
        best = None
        for root in range(n):
            u = root
            while seen[u] < 0 and prev[u] >= 0:
                seen[u] = root
                u = edges[prev[u]].source
            if seen[u] != root:
                continue
            cycle = []
            v = u
            while True:
                a = edges[prev[v]]
                cycle.append(a)
                v = a.source
                if v == u:
                    break
            value = Fraction(sum(a.full * width + a.partial * extra for a in cycle),
                             sum(a.ticks for a in cycle))
            if value > threshold and (best is None or value > best[0]):
                best = value, tuple(reversed(cycle))
        if best:
            return best
    raise ArithmeticError("Relaxable graph without a positive cycle")


def _optimize(n, arcs, fraction, left, right, r, s):
    """Exact max ratio. Bisection bounds the cost of direct witness improvements."""
    extra = fraction.numerator
    width = fraction.denominator
    first = max((left, right), key=lambda a: a.value(fraction))
    low = first.value(fraction) * width
    top = Fraction(r * width, s)
    witness = None
    # The total time of a simple cycle is at most this integer.
    bound = n * max(a.ticks for a in arcs)
    direct = True
    while top > low:
        target = low if direct or (top-low)*bound**2 < 1 else (low+top)/2
        step = _improvement(n, arcs, width, extra, target)
        if step is None:
            top = target
            direct = False
        else:
            low, witness = step
            if low > top:
                raise ArithmeticError("Inconsistent replica rate interval")
            direct = not direct
    if witness is None:
        return first
    ticks = sum(a.ticks for a in witness)
    offset = 0
    starts = []
    for a in witness:
        starts.extend(((t + offset) % ticks, full) for t, full in a.starts)
        offset += a.ticks
    result = Mix(ticks, tuple(sorted(starts)))
    if result.value(fraction) * width != low:
        raise ArithmeticError("Invalid cycle witness")
    return result


def _cross(left: Mix, right: Mix) -> Fraction:
    return Fraction(left.full * right.ticks - right.full * left.ticks,
                    right.partial * left.ticks - left.partial * right.ticks)


def _envelope(n, arcs, ends, r, s):
    pending = [ends]
    curves = []
    while pending:
        left, right = pending.pop()
        point = _cross(left, right)
        middle = _optimize(n, arcs, point, left, right, r, s)
        if middle.value(point) > left.value(point):
            pending.extend(((middle, right), (left, middle)))
            continue
        # A tie in a scalar subproblem may return a non-extreme line.
        while len(curves) > 1 and _cross(curves[-2], curves[-1]) == _cross(curves[-1], left):
            curves.pop()
        curves.append(left)
    while len(curves) > 1 and _cross(curves[-2], curves[-1]) == _cross(curves[-1], ends[1]):
        curves.pop()
    return tuple(curves + [ends[1]])


def replica_frontier(replicas: int, service: int, gap: int, *, state_limit: int = 2048) -> ReplicaFrontier:
    """All supported patterns for all batch widths in the partial last group.

    Times must be integer ticks. The delay ratio determines the graph. The
    state budget is only used away from the two closed-form residue classes.
    """
    replica_bounds(1, replicas, 1, service, gap)
    if type(state_limit) is not int or state_limit < 1:
        raise ValueError("Expected a positive state budget")
    scale = gcd(service, gap)
    r, s, d = replicas, service // scale, (service + gap) // scale
    m, remainder = divmod(r * d, s)
    if not remainder:
        raise ValueError("Integral timing ratio has no partial-batch trade-off. Use replica_bounds")
    states = n = 0
    ends = _ends(r, s, d, m)
    if m % r in (0, r-1):
        curves = ends
    else:
        states, n, arcs = _decisions(r, s, d, m, state_limit)
        curves = _envelope(n, arcs, ends, r, s)
    points = tuple(_cross(x, y) for x, y in zip(curves, curves[1:]))
    if not all(a < b for a, b in zip((0, *points), (*points, 1))):
        raise ArithmeticError("Invalid replica frontier")
    patterns = tuple(Mix(a.ticks*scale, tuple((t*scale, f) for t, f in a.starts)) for a in curves)
    return ReplicaFrontier(replicas, service, gap, m, patterns, points, states, n)


def solve_band(k: int, r: int, b: int, s: int, gap: int, limit: int) -> ReplicaPeriod:
    """Solve a single interior population without constructing the full envelope."""
    scale = gcd(s, gap)
    length = s // scale
    d = (s + gap) // scale
    m, extra = divmod(k, b)
    states, n, arcs = _decisions(r, length, d, m, limit)
    mix = _optimize(n, arcs, Fraction(extra, b), *_ends(r, length, d, m), r, length)
    return ReplicaPeriod(k, r, b, s, gap, mix.ticks * scale,
                         tuple((t * scale, b if full else extra) for t, full in mix.starts), states)


def certified_replica_bounds(clients: int, replicas: int, width: int, service: int, gap: int,
                             precision: int, *, state_limit: int = 2048) -> ReplicaBounds:
    """A rigorous [lower, upper] with upper/lower <= 1 + 1/precision.

    Use the constant-time bound first, otherwise solve one coarser grid.
    Limits raise errors. The approximation only bounds the uniform model.
    """
    if any(type(x) is not int or x < 1 for x in (precision, state_limit)):
        raise ValueError("Expected a positive precision and state budget")
    original = replica_bounds(clients, replicas, width, service, gap)
    if original.upper * precision <= original.lower * (precision + 1):
        return original
    d = service + gap
    for q in range(1, (precision * service + d - 1) // d + 1):
        coarse = (q*d + service - 1) // service
        if coarse * service * precision <= q * d * (precision + 1):
            break
    plan = fastest_replica_period(clients, replicas, width, q, coarse-q, state_limit=state_limit)
    lower = max(original.lower, plan.rate * q / service)
    upper = min(original.upper, plan.rate * coarse / d)
    if lower > upper or upper * precision > lower * (precision + 1):
        raise ArithmeticError("Inconsistent precision bound")
    return ReplicaBounds(lower, upper, original.saturation, original.fixed_saturation)
