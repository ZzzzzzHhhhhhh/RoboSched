"""Bound observation work in front of a shared decision service.

All methods run on the event loop. A reservation covers one complete read
and decision, never a tool mutation. No predicted cost can drop an action.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from statistics import median_low
from time import monotonic_ns


@dataclass(frozen=True)
class Capacity:
    spacing: Fraction
    window: int
    decision_limited: bool


def capacity(read: int, decide: int, apply: int, *, tools: int, decisions: int, live: int) -> Capacity:
    """Work bounds for a homogeneous observe, decide, apply cycle.

    Shared tools perform both observation and application. A credit spans
    observation through decision. The returned credit count is necessary
    to reach the work bound, without a promise of attainability.
    """
    if any(type(x) is not int or x < 1 for x in (tools, decisions, live)):
        raise ValueError("Resource counts must be positive integers")
    if any(type(x) is not int or x < 0 for x in (read, decide, apply)) or read+decide == 0:
        raise ValueError("Expected nonnegative times with positive read plus decision cost")
    model = Fraction(decide, decisions)
    spacing = max(model, Fraction(read+apply, tools), Fraction(read+decide+apply, live))
    return Capacity(spacing, ceil((read+decide)/spacing), model == spacing)


def release_delay(reads, decisions, late_cost=4):
    """Predicted offset from decision start for the next observation.

    Minimize earliness + late_cost * tardiness over the product of the two
    empirical duration samples. A negative offset is infeasible.
    """
    if type(late_cost) is not int or late_cost < 1:
        raise ValueError("Expected a positive integer late cost")
    reads, decisions = tuple(reads), tuple(decisions)
    if not reads or not decisions or any(type(t) is not int or t < 0 for t in reads + decisions):
        raise ValueError("Provide nonempty samples of nonnegative integer durations")
    offsets = sorted(d-r for d in decisions for r in reads)
    return max(0, offsets[(len(offsets)-1)//(1+late_cost)])


def lead_ns(now, *, width, pending, finishing, read_ns, margin_ns):
    """Time to defer the next read. The estimate is only an admission hint.

    pending includes reads, queued decisions and running decisions. For a
    future seat with no measured departure yet, wake on a completion.
    """
    if pending < width:
        return 0
    index = pending - width
    if index >= len(finishing):
        return None
    return max(0, sorted(finishing)[index] - now - read_ns - margin_ns)


class Gate:
    def __init__(self, limits):
        self.limits = limits
        self.pending = 0
        self.peak = 0
        self.running = {}
        self.reads = {}
        self.decisions = {}
        self.effects = {}
        self.ticket = asyncio.Lock()
        self.changed = asyncio.Event()

    def _notify(self):
        self.changed.set()
        self.changed = asyncio.Event()

    def _wait(self, kind):
        opt = self.limits
        if opt.mode == "eager":
            return 0
        if opt.mode == "adaptive":
            return self._adaptive(kind)
        if self.pending >= opt.decisions + opt.ahead:
            return None
        if opt.mode == "window":
            return 0
        read = self.reads.get(kind)
        # Explore a new read class as soon as it fits. For a new service
        # class use the current start as an optimistic completion time.
        if not read:
            return 0
        return lead_ns(monotonic_ns(), width=opt.decisions, pending=self.pending,
                       finishing=[start + median_low(self.decisions[tag])
                                  if self.decisions.get(tag) else start
                                  for start, tag in self.running.values()], read_ns=median_low(read),
                       margin_ns=opt.margin_ns)

    def _adaptive(self, kind):
        opt = self.limits
        read = self.reads.get(kind)
        service = self.decisions.get(kind)
        if not read or not service:
            return 0 if self.pending < opt.decisions + 1 else None
        plan = capacity(max(1, median_low(read)), median_low(service),
                        median_low(self.effects.get(kind, (0,))), tools=opt.tools,
                        decisions=opt.decisions, live=opt.live)
        if self.pending >= max(plan.window, opt.decisions):
            return None
        if not plan.decision_limited or self.pending < opt.decisions:
            return 0
        # Predict the service of the jobs actually occupying the lanes,
        # paired with the read cost of the incoming class.
        due = sorted(start + release_delay(read, self.decisions[tag], opt.late_cost)
                     if self.decisions.get(tag) else start for start, tag in self.running.values())
        i = self.pending - opt.decisions
        if i >= len(due):
            return None
        return max(0, due[i] - monotonic_ns() - opt.margin_ns)

    async def reserve(self, kind):
        # Only the head waits for a clock prediction. Other submitters
        # retain their queue order even when timeouts and signals race.
        async with self.ticket:
            while True:
                delay = self._wait(kind)
                if delay == 0:
                    self.pending += 1
                    self.peak = max(self.peak, self.pending)
                    return
                event = self.changed
                if delay is None:
                    await event.wait()
                else:
                    try:
                        await asyncio.wait_for(event.wait(), delay/1e9)
                    except asyncio.TimeoutError:
                        pass

    def read(self, kind, elapsed):
        self.reads.setdefault(kind, deque(maxlen=17)).append(elapsed)
        self._notify()

    def start(self, key, kind, now):
        self.running[key] = now, kind
        self._notify()

    def finish(self, key, kind, elapsed):
        del self.running[key]
        self.decisions.setdefault(kind, deque(maxlen=17)).append(elapsed)
        self._notify()

    def applied(self, kind, elapsed):
        self.effects.setdefault(kind, deque(maxlen=17)).append(elapsed)
        self._notify()

    def release(self):
        self.pending -= 1
        self._notify()
