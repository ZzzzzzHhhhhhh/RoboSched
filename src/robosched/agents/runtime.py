"""Asynchronous scheduling for independent, stateful tool-use sessions.

The runner owns resources and ordering. The adapter owns the state guard
and any external effects. No actions or observations are written to disk.
"""
from __future__ import annotations

import asyncio
import hashlib
import heapq
import json
import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from time import monotonic_ns
from typing import Any, AsyncContextManager, Callable, Iterable, Protocol

from .admission import Gate
from .clocks import Clock, Starts


def _count(name, n, minimum):
    if type(n) is not int or n < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _name(name, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a non-empty {name}")


def digest(value) -> str:
    """Stable digest for JSON values, without coerced keys or non-finite numbers."""
    def check(x):
        if type(x) is dict:
            for key, child in x.items():
                if type(key) is not str:
                    raise TypeError("Action keys must be strings")
                check(child)
        elif type(x) is list:
            for child in x:
                check(child)
        elif x is not None and type(x) not in (str, int, float, bool):
            raise TypeError("Supply a JSON action or state receipt")

    check(value)
    raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class Limits:
    live: int = 8
    tools: int = 4
    decisions: int = 1
    mode: str = "paced"
    ahead: int = 1
    margin_ns: int = 0
    late_cost: int = 4
    locality: int = 0

    def __post_init__(self):
        for name in ("live", "tools", "decisions"):
            _count(name, getattr(self, name), 1)
        _count("ahead", self.ahead, 0)
        _count("margin_ns", self.margin_ns, 0)
        _count("late_cost", self.late_cost, 1)
        _count("locality", self.locality, 0)
        if self.mode not in ("eager", "window", "paced", "adaptive"):
            raise ValueError("Use eager, window, paced or adaptive")


@dataclass(frozen=True)
class View:
    """An observation and a receipt binding the input to the guarded state."""
    token: str
    data: Any

    def __post_init__(self):
        _name("observation token", self.token)


@dataclass(frozen=True)
class Outcome:
    """A tool receipt. Use complete(token) for an unscored final result.

    A numerical score including zero also marks the session as complete.
    """
    token: str
    score: float | None = None
    finished: bool = False

    def __post_init__(self):
        _name("result token", self.token)
        if type(self.finished) is not bool:
            raise TypeError("finished must be a boolean")
        if self.score is not None and (
                type(self.score) not in (int, float) or not math.isfinite(self.score)):
            raise ValueError("Expected a finite numeric score or None")

    @classmethod
    def complete(cls, token: str) -> Outcome:
        return cls(token, finished=True)

    @property
    def terminal(self):
        return self.finished or self.score is not None


@dataclass(frozen=True)
class Changed:
    """The adapter guarantees that this attempt had NO effect."""
    reason: str = "changed"

    def __post_init__(self):
        if self.reason not in ("changed", "expired"):
            raise ValueError("Only confirmed uncommitted attempts may be refreshed")


class Session(Protocol):
    """Optionally implement async wait_ready() to await an external event.

    The hook consumes only the live session. It must not do work on a
    metered tool, snapshot input, start a prepared clock, or commit effects.
    A readiness notification is only a hint. The following read is authoritative.
    """
    async def observe(self) -> View | Outcome:
        """Read a snapshot, or report an already terminal session."""
        ...

    async def decide(self, observation: View) -> Any:
        """Return a JSON action. Never perform the effect in this method."""
        ...

    async def apply(self, observation: View, action: Any, deadline_ns: int | None) -> Outcome | Changed:
        """Validate state and deadline at the effect boundary, or return Changed.

        Raise on an uncertain commit. A timeout or lost reply does not prove
        that retrying is safe. Local deadlines use time.monotonic_ns().
        """
        ...


@dataclass(frozen=True)
class Job:
    key: str
    open: Callable[[], AsyncContextManager[Session]]
    kind: str = "default"
    max_steps: int = 64
    max_refresh: int = 0
    max_age_ns: int | None = None
    clock: Clock | None = None
    reuse_key: str | None = None

    def __post_init__(self):
        _name("job key", self.key)
        _name("service class", self.kind)
        if self.reuse_key is not None:
            _name("reusable resource", self.reuse_key)
        if not callable(self.open):
            raise TypeError("Supply an async context manager factory")
        _count("max_steps", self.max_steps, 1)
        _count("max_refresh", self.max_refresh, 0)
        if self.max_age_ns is not None:
            _count("max_age_ns", self.max_age_ns, 1)
        if self.clock is not None and not isinstance(self.clock, Clock):
            raise TypeError("Use Clock for the session's external time budget")


@dataclass(frozen=True)
class Attempt:
    status: str
    input_hash: str
    action_hash: str | None
    output_hash: str | None
    score: float | None
    # All clocks are nanoseconds relative to the start of this run.
    ready: int
    admitted: int
    read: int
    observed: int
    deciding: int | None
    decided: int | None
    applying: int | None
    finished: int
    waiting: int | None = None
    terminal: bool = False

    @property
    def age_ns(self):
        return None if self.applying is None else self.applying - self.read


@dataclass(frozen=True)
class Result:
    key: str
    kind: str
    status: str
    score: float | None
    opened: int
    closed: int
    attempts: tuple[Attempt, ...]
    activated: int | None = None

    @property
    def trace(self):
        """Compare receipts and every attempted decision, excluding timing."""
        return digest([self.key, self.kind, self.status, self.score, [
            [a.status, a.input_hash, a.action_hash, a.output_hash, a.score] for a in self.attempts]])


@dataclass(frozen=True)
class Run:
    limits: Limits
    elapsed_ns: int
    peak_pending: int
    results: tuple[Result, ...]
    peak_active_clocks: int = 0
    slots: tuple[tuple[str, int], ...] = ()

    def differences(self, other: Run) -> tuple[str, ...]:
        def index(items):
            cases = {x.key: x.trace for x in items}
            if len(cases) != len(items):
                raise ValueError("Duplicate case")
            return cases

        a, b = index(self.results), index(other.results)
        return tuple(sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k)))


class _Runner:
    def __init__(self, limits):
        self.gate = Gate(limits)
        self.clocks = Starts()
        self.tools = asyncio.Semaphore(limits.tools)
        self.decisions = asyncio.Semaphore(limits.decisions)
        self.origin = monotonic_ns()

    def now(self):
        return monotonic_ns() - self.origin

    async def turn(self, job, session):
        waiting = None
        wait_ready = getattr(session, "wait_ready", None)
        if wait_ready is not None:
            waiting = self.now()
            if await wait_ready() is not None:
                raise TypeError("wait_ready() must return None. Read state in observe()")
        ready = self.now()
        gate = self.gate
        await gate.reserve(job.kind)
        admitted = self.now()
        deciding = decided = applying = signature = None

        def record(receipt, *, terminal_read=False):
            if isinstance(receipt, Changed):
                status, token, score = receipt.reason, None, None
            elif isinstance(receipt, Outcome):
                status = "terminal" if terminal_read else "applied"
                token, score = digest(receipt.token), receipt.score
            else:
                raise TypeError("Expected an Outcome or an explicit Changed receipt")
            return Attempt(status, digest(view.token), signature, token, score, ready, admitted,
                           read, observed, deciding, decided, applying, self.now(), waiting,
                           isinstance(receipt, Outcome) and receipt.terminal)

        try:
            async with self.tools:
                read = self.now()
                view = await session.observe()
                observed = self.now()
            if isinstance(view, Outcome) and view.terminal:
                return record(view, terminal_read=True)
            if not isinstance(view, View):
                raise TypeError("Expected a View or a terminal Outcome")
            gate.read(job.kind, observed - read)
            deadline = self.origin + read + job.max_age_ns if job.max_age_ns is not None else None
            async with self.decisions:
                if deadline is not None and monotonic_ns() >= deadline:
                    return record(Changed("expired"))
                deciding = self.now()
                gate.start(job.key, job.kind, self.origin + deciding)
                try:
                    action = await session.decide(view)
                    decided = self.now()
                    signature = digest(action)
                finally:
                    gate.finish(job.key, job.kind, self.now() - deciding)
        finally:
            gate.release()
        async with self.tools:
            if deadline is not None and monotonic_ns() >= deadline:
                return record(Changed("expired"))
            applying = self.now()
            outcome = await session.apply(view, action, deadline)
            if isinstance(outcome, Outcome):
                gate.applied(job.kind, self.now() - applying)
            return record(outcome)

    async def job(self, job):
        try:
            return await self._job(job)
        finally:
            self.clocks.leave(job.key)

    async def _job(self, job):
        activated = None
        if job.clock and not job.clock.prepared:
            activated = await self.clocks.enter(job) - self.origin
        opened = self.now()
        attempts = []
        steps = refreshed = 0
        status = "step_limit"
        exited = False
        async with job.open() as session:
            if job.clock and job.clock.prepared:
                activated = await self.clocks.enter(job) - self.origin
            while steps < job.max_steps:
                event = await self.turn(job, session)
                attempts.append(event)
                if job.clock:
                    self.clocks.progress(job, event)
                if event.status in ("changed", "expired"):
                    if refreshed >= job.max_refresh:
                        status = event.status
                        break
                    refreshed += 1
                    continue
                steps += int(event.status == "applied")
                if event.terminal:
                    status = "complete"
                    break
            exited = True
            # Cleanup does not hold the external clock of a finished job.
            self.clocks.leave(job.key)
        if not exited:
            raise RuntimeError("Session suppressed an error")
        return Result(job.key, job.kind, status, attempts[-1].score, opened, self.now(), tuple(attempts),
                      activated)


class _Ready:
    """One heap entry per runnable service class. No waiter uses a live slot."""

    def __init__(self, jobs, slots, live, locality):
        self.queues = {}
        self.free = {}
        self.recent = {}
        self.rank = {}
        self.live = live
        self.slots = slots
        self.locality = locality
        self.heads = []
        self.arrivals = 0
        for job in jobs:
            self.add(job)

    def add(self, job):
        kind = job.kind
        group = self.queues.setdefault(kind, deque())
        self.free.setdefault(kind, self.slots.get(kind, self.live))
        if not group and self.free[kind]:
            heapq.heappush(self.heads, (self.arrivals, kind))
        position = self.rank.get(kind, 0)
        group.append((self.arrivals, position, job))
        self.rank[kind] = position+1
        self.arrivals += 1

    def take(self):
        if not self.heads:
            return None
        _, kind = heapq.heappop(self.heads)
        q = self.queues[kind]
        target = self.recent.pop(kind, None)
        # Use original ranks within the class. Repeatedly searching a
        # sliding window of pending entries could starve the oldest job.
        index = 0
        if self.locality and target is not None:
            stop = q[0][1] + self.locality
            for i, (_, rank, candidate) in enumerate(q):
                if rank > stop:
                    break
                if candidate.reuse_key == target:
                    index = i
                    break
        _, _, job = q[index]
        del q[index]
        self.free[kind] -= 1
        if self.free[kind] and q:
            heapq.heappush(self.heads, (q[0][0], kind))
        return job

    def release(self, job):
        kind = job.kind
        self.recent[kind] = job.reuse_key
        q = self.queues[kind]
        if not self.free[kind] and q:
            heapq.heappush(self.heads, (q[0][0], kind))
        self.free[kind] += 1


def _options(limits, slots):
    if not isinstance(limits, Limits):
        raise TypeError("Expected Limits")
    if slots is not None and not isinstance(slots, Mapping):
        raise TypeError("Use a mapping from service class to a session cap")
    slots = dict(slots or {})
    for name, n in slots.items():
        _name("service class", name)
        _count("slots", n, 1)
    return slots


async def _together(tasks):
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def run(jobs: Iterable[Job], limits: Limits = Limits(), *,
              slots: Mapping[str, int] | None = None) -> Run:
    """Execute each job once. Fail the run on exceptions or ambiguous effects.

    The live limit includes context construction and cleanup. Tools count
    simultaneous reads and applications. Decision slots are separate.
    Optional per-kind session caps keep queued requests for a full backend
    from occupying slots needed by a different backend. Select the earliest
    runnable class in input order. Optional locality permits at most that
    many later jobs within a class to pass an older one to reuse a released
    resource. The adapter checks compatibility and owns isolation and reset.
    Return results in the original order.
    Await all cancelled siblings before returning control to the caller.
    """
    slots = _options(limits, slots)
    jobs = list(jobs)
    if not jobs or not all(isinstance(j, Job) for j in jobs) or len({j.key for j in jobs}) != len(jobs):
        raise ValueError("Expected a nonempty list of uniquely keyed jobs")
    runtime = _Runner(limits)
    queue = _Ready(jobs, slots, limits.live, limits.locality)
    completed = {}

    async def worker():
        # With a closed manifest, releasing a single session can enable at
        # most one additional runnable job. Surplus workers may retire.
        while (job := queue.take()) is not None:
            try:
                completed[job.key] = await runtime.job(job)
            finally:
                queue.release(job)

    await _together([asyncio.create_task(worker()) for _ in range(min(len(jobs), limits.live))])
    elapsed = runtime.now()
    return Run(limits, elapsed, runtime.gate.peak, tuple(completed[j.key] for j in jobs),
               runtime.clocks.peak, tuple(sorted(slots.items())))
