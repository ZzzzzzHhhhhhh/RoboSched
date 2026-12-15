"""Local opening estimates for one measured service lane.

The integer cut itself is exact for a homogeneous group. The projected
work of a running sweep, worker timing and common target are estimates.
Only leases still in the coordinator's queue are affected.
"""
from __future__ import annotations

from collections import Counter
from math import ceil, isfinite

from .openings import opening_limit


class OpeningWindow:
    """Price the remaining work once per pull, and bucket owners by group."""

    def __init__(self, curve, width, pending, owners, reset_s, build_s, inactive):
        b = self.width = curve.capacity
        self.tick = curve.service
        d = self.spacing = 1 + ceil(curve.gap/self.tick)
        self.pending = pending
        self.owners = owners
        self.cached = {}
        counts = Counter(q for arr in owners.values() for q in arr)
        for n, p in pending.values():
            counts[p] += n
        self.total = sum(k*v for k, v in counts.items())
        peak = max(counts)
        # Optimistic simultaneous supply, ignoring later cold starts.
        minimum = max((self.total+b-1)//b, (peak-1)*d+(counts[peak]+b-1)//b)
        # Forecast the time that setup and execution occupy a worker.
        # CPU work can overlap policy service. Take their maximum.
        setup = sum(n for n, _ in pending.values()) * reset_s + inactive*build_s
        self.setup_ticks = ceil(setup/self.tick)
        self.worker_ticks = max(0, self.total*d-(d-1)*width) + self.setup_ticks
        self.ticks = max(minimum, (self.worker_ticks+width-1)//width)
        self.long = self.ticks//d+1
        self.last = counts[self.long]

    def limit(self, key):
        # Other groups contribute their current and independent pending
        # chains to the common lower bound. Check each potential opening
        # with the candidate group's own pending jobs concatenated.
        if key not in self.cached:
            n, p = self.pending[key]
            base = self.owners.get(key, ())
            outside = self.last - sum(q == self.long for q in base) - n*int(p == self.long)
            self.cached[key] = opening_limit(base, n, p, self.width, self.spacing, self.ticks,
                                             occupied_tail=outside)
        return self.cached[key]

    def assign(self, key):
        n, p = self.pending[key]
        self.owners.setdefault(key, []).append(p)
        self.pending[key] = (n-1, p)
        self.cached.pop(key, None)

    def decision(self, key, setup_s, warm_s, hit):
        """Prefer a warm lease if one more such lease still leaves time to open."""
        limit = self.limit(key)
        release = ceil(setup_s/self.tick)
        delay = ceil(warm_s/self.tick)
        if limit.extra and limit.latest < release + delay:
            tier = 0
        elif hit:
            tier = 1
        elif not limit.extra:
            tier = 3
        else:
            tier = 2
        return tier, limit, release, delay

    def trace(self, key, decision):
        tier, limit, release, delay = decision
        n, p = self.pending[key]
        loads = self.owners.get(key, ())
        return dict(ticks=self.ticks, total=self.total, worker_ticks=self.worker_ticks,
                    setup_ticks=self.setup_ticks, spacing=self.spacing, occupied=self.last,
                    owners=list(loads), jobs=n, requests=p, capacity=limit.capacity, extra=limit.extra,
                    latest=limit.latest, activation=release, deferral=delay, tier=tier)


def make_window(curve, width, reset, build, groups, local, counts, sizes, demand, warm):
    if not curve or not groups or not all(isfinite(x) and 0 <= x <= 1e6 for x in
                                            (curve.service, curve.gap, reset, build)):
        return None
    if not (curve.service >= 1e-6 and 0 < curve.capacity <= 10**6 and 0 < curve.stride <= 10**6):
        return None
    if any(n != 1 for n in sizes):
        return None
    pending = {k: (counts(k), max(1, ceil(demand[k] / curve.stride))) for k in groups}
    inactive = sum(not local.get(k) and k not in warm for k in groups)
    return OpeningWindow(curve, width, pending, local, reset, build, inactive)
