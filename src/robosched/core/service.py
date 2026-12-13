"""Piecewise constant per-worker step rates for event-driven evaluation replay."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class Job:
    node: str
    worker: int
    item: str
    start: float
    ready: float
    remaining: float
    switched: bool = False
    backup: bool = False


class Service:
    """Advance only to the next arrival, setup end, rate change or completion.

    Setup jobs reserve a slot but do not consume step throughput. A held
    checkpoint reload stalls the whole pool. All simultaneous completions are
    collected before new work is dispatched.
    """

    def __init__(self, specs: list[Any]):
        self.specs = {s.node_id: s for s in specs}
        self.running: dict[str, dict[str, Job]] = {}
        self.now = 0.0

    def add(self, job: Job) -> None:
        queue = self.running.setdefault(job.node, {})
        if job.item in queue or len(queue) >= self.specs[job.node].concurrency:
            raise ValueError("invalid slot assignment")
        queue[job.item] = job

    def remove(self, node: str, item: str) -> Job:
        job = self.running[node].pop(item)
        if not self.running[node]:
            del self.running[node]
        return job

    def advance(self, next_arrival: float = math.inf) -> list[tuple[Job, int]]:
        while True:
            end = next_arrival
            processing = []
            for nid, jobs in self.running.items():
                spec = self.specs[nid]
                drift = spec.drift_at_s
                if drift is not None and self.now < drift:
                    end = min(end, drift)
                busy = []
                for job in jobs.values():
                    if job.ready <= self.now:
                        busy.append(job)
                    else:
                        end = min(end, job.ready)
                if busy:
                    rate = spec.rate_at(len(busy), self.now)
                    end = min(end, self.now + min(j.remaining for j in busy) / rate)
                    processing.append((busy, rate))
            if not math.isfinite(end) or end < self.now:
                raise RuntimeError("replay stalled or time moved backwards")
            finished = []
            for busy, rate in processing:
                for job in busy:
                    job.remaining -= rate * (end - self.now)
                    if job.remaining <= max(1e-8, rate * math.ulp(end) * 4):
                        self.remove(job.node, job.item)
                        finished.append((job, len(busy)))
            self.now = end
            if finished or end >= next_arrival:
                return finished
