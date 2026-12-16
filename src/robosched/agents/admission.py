"""Bound observation work in front of a shared decision service.

All methods run on the event loop. A reservation covers one complete read
and decision, never a tool mutation. No predicted cost can drop an action.
"""
from __future__ import annotations

import asyncio
from collections import deque
from statistics import median_low
from time import monotonic_ns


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
        self.ticket = asyncio.Lock()
        self.changed = asyncio.Event()

    def _notify(self):
        self.changed.set()
        self.changed = asyncio.Event()

    def _wait(self, kind):
        opt = self.limits
        if opt.mode == "eager":
            return 0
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
                       finishing=self.running.values(), read_ns=median_low(read),
                       margin_ns=opt.margin_ns)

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
        history = self.decisions.get(kind)
        self.running[key] = now + (median_low(history) if history else 0)
        self._notify()

    def finish(self, key, kind, elapsed):
        del self.running[key]
        self.decisions.setdefault(kind, deque(maxlen=17)).append(elapsed)
        self._notify()

    def release(self):
        self.pending -= 1
        self._notify()
