"""Control when autonomous clocks start. Never change or pause an external timer."""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from time import monotonic_ns


@dataclass(frozen=True)
class Clock:
    """Advertised length of a session in nanoseconds, used for planning.

    If prepared, opening only allocates private resources. No external clock
    or effect may start before the first observe() call. Otherwise admission
    must precede opening. The adapter always owns the actual clock.
    """
    duration_ns: int
    prepared: bool = False

    def __post_init__(self):
        if type(self.duration_ns) is not int or self.duration_ns < 1 or type(self.prepared) is not bool:
            raise ValueError("Specify a positive clock duration and a boolean prepared flag")


def fits(reservations, *, work_ns, budget_ns):
    """A conservative work test on one serial server.

    Each existing pair gives remaining work and time to expiry. Any
    non-idling permutation of these workloads fits iff all work finishes
    by the earliest deadline. Online work estimates need not be exact.
    """
    reservations = tuple(reservations)
    if any(type(x) is not int or x < 0 for x in (work_ns, budget_ns)):
        raise ValueError("Expected integer work and budget")
    total, available = work_ns, budget_ns
    for work, left in reservations:
        if type(work) is not int or work < 0 or type(left) is not int:
            raise ValueError("Invalid reservation")
        total += work
        available = min(available, left)
    return total <= available


class Starts:
    """First-come admission among ready sessions. No incomplete job is skipped."""
    def __init__(self):
        self.ticket = asyncio.Lock()
        self.changed = asyncio.Event()
        self.active = {}
        self.cost = {}
        self.peak = 0

    def _notify(self):
        self.changed.set()
        self.changed = asyncio.Event()

    def _estimate(self, kind):
        history = self.cost.get(kind)
        if not history:
            return None
        return sorted(history)[(9*len(history)-1)//10]

    def _allows(self, job):
        if not self.active:
            # Progress even on an unknown or individually infeasible job.
            return True
        unit = self._estimate(job.kind)
        if unit is None:
            return False
        now = monotonic_ns()
        reservations = []
        for kind, rounds, end in self.active.values():
            other = self._estimate(kind)
            if other is None:
                return False
            reservations.append((rounds*other, end-now))
        return fits(reservations, work_ns=(job.max_steps+job.max_refresh)*unit,
                    budget_ns=job.clock.duration_ns)

    async def enter(self, job):
        async with self.ticket:
            while not self._allows(job):
                await self.changed.wait()
            now = monotonic_ns()
            self.active[job.key] = (job.kind, job.max_steps+job.max_refresh, now+job.clock.duration_ns)
            self.peak = max(self.peak, len(self.active))
            return now

    def progress(self, job, event):
        if event.status == "applied":
            work = event.observed-event.read + event.decided-event.deciding + event.finished-event.applying
            self.cost.setdefault(job.kind, deque(maxlen=33)).append(max(1, work))
        kind, rounds, end = self.active[job.key]
        self.active[job.key] = (kind, rounds-1, end)
        self._notify()

    def leave(self, key):
        if key in self.active:
            del self.active[key]
            self._notify()
