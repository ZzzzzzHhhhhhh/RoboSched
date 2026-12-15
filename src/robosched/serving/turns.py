"""Optional, local control of concurrent simulation *after* policy replies.

Only the order of releasing already computed actions changes. Never predict
an observation, run a policy twice or interrupt a simulator. The bound covers
client work from an action reply to the next request or episode_end. Building
an environment and settling before the first request are separate stages.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from statistics import median
from typing import Any


def guarded_first(jobs: list[tuple[float, float]], slack: float) -> int:
    """Fastest first completion subject to a one-slot drain-time guarantee.

    A job takes p seconds on the slot then has an independent tail of q
    seconds. All jobs are ready. Largest q first minimizes max(C_i + q_i).
    Moving job j to the front delays only the preceding jobs, each by p_j.
    For a fixed first job the same tail order is optimal for the remainder.
    Thus one prefix scan finds all feasible first choices after sorting.
    This is a snapshot result. Durations in the online scheduler are estimates.
    """
    if (not jobs or not math.isfinite(slack) or slack < 0 or any(
        not math.isfinite(p) or p <= 0 or not math.isfinite(q) or q < 0 for p, q in jobs
    )):
        raise ValueError("Expected positive work and non-negative tails and slack")
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i][1])
    prefix = [0.0]
    elapsed = 0.0
    for i in order:
        p, q = jobs[i]
        elapsed += p
        prefix.append(max(prefix[-1], elapsed + q))
    bound = prefix[-1] + slack
    return min((i for j, i in enumerate(order) if prefix[j] + jobs[i][0] <= bound),
               key=lambda i: (jobs[i][0], -jobs[i][1], i))


@dataclass
class Chain:
    group: str
    limit: int
    depth: int = 1
    infer_s: float = 0.0
    gaps: deque = field(default_factory=lambda: deque(maxlen=5))


@dataclass
class Turn:
    request: Any
    arrived: float
    sequence: int
    caas: tuple


class SimulationWindow:
    """Grant simulation slots to replies, without blocking the batch thread.

    A client has one outstanding action at a time. Joining the next inference
    queue relinquishes its grant before anyone waits for a policy response.
    Disconnects release a grant but never contribute a completed length.
    """

    orders = ("fcfs", "caas", "tail")

    def __init__(self, slots, order, width, *, clock=time.monotonic):
        if (type(slots) is not int or slots < 1 or type(width) is not int
                or width < 1 or order not in self.orders):
            raise ValueError("Expected positive window, batch width and supported order")
        self.slots, self.order, self.width = slots, order, width
        self._clock = clock
        self._origin = clock()
        self._lock = threading.Lock()
        self._chains: dict[object, Chain] = {}
        self._ready: list[Turn] = []
        self._running: dict[object, float] = {}
        self._service = deque(maxlen=32)
        self._gaps = deque(maxlen=128)
        self._lengths = OrderedDict()
        self._closed = False
        self.granted = self.finished = self.disconnected = self.peak = 0
        self.wait_s = self.sim_s = self.max_wait_s = 0.0
        self.decisions = self.reordered = self.oldest = self.queued = 0
        self._sequence = 0

    def arrive(self, client, context):
        """Validate scheduling metadata outside the observation/model path."""
        if not (isinstance(context, (list, tuple)) and len(context) == 3
                and isinstance(context[0], str) and 0 < len(context[0]) <= 512
                and type(context[1]) is int and type(context[2]) is int
                and 1 <= context[1] <= context[2] <= 10000000):
            raise ValueError("Missing or invalid simulation turn")
        group, depth, limit = context
        with self._lock:
            if self._closed:
                raise ValueError("Simulation window closed")
            chain = self._chains.get(client)
            if chain is None:
                if depth != 1:
                    raise ValueError("Missing first simulation turn")
                self._chains[client] = Chain(group, limit)
            else:
                if (client not in self._running or chain.depth + 1 != depth
                        or chain.limit != limit or chain.group != group):
                    raise ValueError("Out-of-order simulation turn")
                now = self._clock()
                gap = max(1e-6, now - self._running.pop(client))
                self.sim_s += gap
                self._gaps.append(gap)
                chain.gaps.append(gap)
                chain.depth = depth
                self._release(now)

    def complete_batch(self, batch, seconds):
        """Queue the whole cohort atomically so selection sees all its replies."""
        with self._lock:
            if self._closed:
                for req in batch:
                    req.error = "Simulation window closed"
                    req.event.set()
                return
            now = self._clock()
            self._service.append(max(seconds, 1e-6))
            for req in batch:
                chain = self._chains[req.client]
                chain.infer_s += seconds
                # Feng et al., arXiv:2611.16661, eqs. 13-16. Use the reported
                # 30 s arrival bands and 1 s duration buckets. Here a turn's
                # measured model service is the time for the batch it joined.
                key = (math.floor((now - self._origin) / 30), -chain.depth,
                       math.ceil(chain.infer_s / chain.depth), self._sequence)
                self._ready.append(Turn(req, now, self._sequence, key))
                self._sequence += 1
            self._release(now)
            self.queued += sum(job.arrived == now and job.sequence >= self._sequence - len(batch)
                               for job in self._ready)

    def _job(self, turn, service, gap):
        chain = self._chains[turn.request.client]
        # Condition on *observed* depth. Two pseudo-observations from a
        # discrete uniform on [depth, horizon] cover unseen task groups.
        lengths = self._lengths.get((chain.group, chain.limit), ())
        remaining = [n - chain.depth for n in lengths if n >= chain.depth]
        estimate = (chain.limit - chain.depth + sum(remaining)) / (2 + len(remaining))
        duration = median(chain.gaps) if chain.gaps else gap
        return duration, estimate * (duration + service)

    def _choose(self, now):
        if self.order == "fcfs":
            return 0
        if self.order == "caas":
            return min(range(len(self._ready)), key=lambda i: self._ready[i].caas)
        service = median(self._service)
        # Keep old replies from being overtaken repeatedly under forecast error.
        if now - self._ready[0].arrived >= max(1.0, 4 * service):
            self.oldest += 1
            return 0
        gap = median(self._gaps) if self._gaps else service
        jobs = [self._job(turn, service, gap) for turn in self._ready]
        # Count requests currently in service or waiting for inference. As
        # they fill the next batch, protect tails more than early returns.
        demand = len(self._chains) - len(self._ready) - len(self._running)
        slack = service * max(0.0, 1.0 - demand / self.width)
        return guarded_first(jobs, slack)

    def _release(self, now):
        while self._ready and len(self._running) < self.slots:
            index = 0
            if len(self._ready) > self.slots - len(self._running):
                self.decisions += 1
                index = self._choose(now)
                self.reordered += int(index != 0)
            entry = self._ready.pop(index)
            self._running[entry.request.client] = now
            self.peak = max(self.peak, len(self._running))
            self.granted += 1
            delay = now - entry.arrived
            self.wait_s += delay
            self.max_wait_s = max(self.max_wait_s, delay)
            entry.request.response["sim_wait_s"] = delay
            entry.request.event.set()

    def end(self, client, *, disconnected=False):
        with self._lock:
            chain = self._chains.get(client)
            if chain is None:
                if disconnected:
                    return
                raise ValueError("Missing active episode")
            now = self._clock()
            if not disconnected and client not in self._running:
                raise ValueError("Missing simulation grant")
            self._chains.pop(client)
            self.sim_s += now - self._running.pop(client, now)
            if disconnected:
                self.disconnected += 1
                self._ready[:] = [t for t in self._ready if t.request.client is not client]
            else:
                self.finished += 1
                key = (chain.group, chain.limit)
                self._lengths.setdefault(key, deque(maxlen=64)).append(chain.depth)
                self._lengths.move_to_end(key)
                if len(self._lengths) > 256:
                    self._lengths.popitem(last=False)
            if not self._closed:
                self._release(now)

    def close(self):
        with self._lock:
            self._closed = True
            for turn in self._ready:
                turn.request.error = "Simulation window closed"
                turn.request.event.set()
            self._ready.clear()

    def stats(self):
        with self._lock:
            return dict(slots=self.slots, order=self.order, grant_peak=self.peak,
                        grants=self.granted, ended=self.finished, abandoned=self.disconnected,
                        running=len(self._running), pending=len(self._ready), active=len(self._chains),
                        simulated_s=self.sim_s, wait_s=self.wait_s, max_wait_s=self.max_wait_s,
                        decisions=self.decisions, reordered=self.reordered, oldest=self.oldest,
                        queued=self.queued)
