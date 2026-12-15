"""Diagnostics for one fixed-width policy replica with closed-loop clients.

An episode cannot issue its next request until the preceding action chunk
is simulated. The discrete model has homogeneous service times, a common
minimum spacing and unlimited resident worlds, all ready initially. Only
spacing=1 provides an unconditional bound on *calls* for the real server.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable


def _positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("Expected a positive integer")
    return n


def chain_slots(queries: Iterable[int], width: int, spacing: int = 1) -> int:
    """Exact optimum in the discrete model, counting idle slots too.

    Consecutive requests from one episode must be at least spacing slots
    apart. See docs/closed_loop.md for the proof and the model's limits.
    """
    _positive(width)
    _positive(spacing)
    total = longest = tied = 0
    for q in queries:
        total += _positive(q)
        if q > longest:
            longest, tied = q, 1
        elif q == longest:
            tied += 1
    if not total:
        return 0
    return max((total + width - 1) // width,
               (longest - 1) * spacing + (tied + width - 1) // width)


@dataclass(frozen=True)
class ServiceTime:
    """Mutually exclusive parts of a fresh, single-replica sweep, in seconds."""

    outer: float
    calls: int
    queries: int
    width: int
    before: float
    collect: float
    idle: float
    busy: float
    after: float
    empty_share: float

    @property
    def mean(self):
        return self.busy / self.calls

    @property
    def fill(self):
        return self.queries / (self.calls * self.width)

    @classmethod
    def measure(cls, *, origin, elapsed, outer, trace, calls, queries, width):
        """Require a complete nonoverlapping trace in one monotonic clock.

        The host timer includes interpreter startup outside the benchmark.
        Charge all such unlocated time to the outer residual, not to model
        loading. Only the measured pre-service part is named 'before'.
        """
        _positive(width)
        _positive(queries)
        if _positive(calls) != len(trace):
            raise ValueError("A complete per-call trace is required")
        if not (all(map(isfinite, (origin, elapsed, outer))) and 0 < elapsed <= outer + 0.02):
            raise ValueError("Invalid time budget")
        before = trace[0][1] - origin
        last = origin + before
        idle = busy = collect = empty = 0.0
        seen = 0
        for arrival, opened, begin, finish, n in trace:
            if not (origin <= arrival <= opened <= begin <= finish <= origin + elapsed + 1e-3
                    and last <= opened + 1e-7 and _positive(n) <= width):
                raise ValueError("Invalid service span or batch occupancy")
            seen += n
            idle += opened - last
            collect += begin - opened
            busy += finish - begin
            empty += (finish - begin) * (1 - n / width)
            last = finish
        if seen != queries:
            raise ValueError("Different request counts in trace and worker logs")
        return cls(outer, calls, seen, width, before, collect, idle, busy,
                   outer - (last - origin), empty)

    def savings(self, other):
        """Exact symmetric product decomposition. No causal claim is implied."""
        if (self.width, self.queries) != (other.width, other.queries):
            raise ValueError("Compare identical workloads and batch widths")
        return {
            "before_s": self.before - other.before,
            "collect_s": self.collect - other.collect,
            "idle_s": self.idle - other.idle,
            "calls_s": (self.calls - other.calls) * (self.mean + other.mean) / 2,
            "per_call_s": (self.mean - other.mean) * (self.calls + other.calls) / 2,
            "outside_s": self.after - other.after,
        }


@dataclass(frozen=True)
class ReplicaTime:
    """Reconcile service spans on one host's monotonic clock.

    The duration with j active callbacks is recorded in active[j]. Include
    gaps from the first collection to the final reply. Simultaneous service
    is one wall interval, even for replicas sharing a physical GPU.
    """

    outer: float
    width: int
    before: float
    active: tuple[float, ...]
    after: float
    lanes: tuple[ServiceTime | None, ...]

    @property
    def queries(self):
        return sum(x.queries for x in self.lanes if x)

    @property
    def busy(self):
        """Sum of callback durations, in replica-seconds."""
        return sum(x.busy for x in self.lanes if x)

    @property
    def empty_share(self):
        return sum(x.empty_share for x in self.lanes if x)

    @property
    def covered(self):
        """Union of all callbacks, in wall seconds."""
        return sum(self.active[1:])

    @classmethod
    def measure(cls, *, origin, elapsed, outer, width, servers):
        lanes = []
        changes = []
        first = float("inf")
        for server in servers:
            trace = server["batch_timing"]
            n, q = server["batches"], server["requests"]
            if type(n) is int and type(q) is int and n == q == 0 and trace == []:
                lanes.append(None)
                continue
            lanes.append(ServiceTime.measure(origin=origin, elapsed=elapsed, outer=outer,
                                             trace=trace, calls=n, queries=q, width=width))
            first = min(first, trace[0][1])
            for _, _, start, stop, _ in trace:
                if stop > start:
                    changes.extend(((start, 1), (stop, -1)))
        if not changes:
            raise ValueError("Expected a nonempty service trace")
        active = [0.] * (1 + len(lanes))
        last = first
        count = 0
        for when, delta in sorted(changes):
            active[count] += when - last
            count += delta
            last = when
        return cls(outer, width, first - origin, tuple(active), outer - (last - origin),
                   tuple(lanes))


def worker_budget(rows, clock: ServiceTime | ReplicaTime, workers):
    """Partition K times wall duration into worker-seconds, independently of CPU time.

    All episodes are local and use one clock. A batch of b requests lasting s
    must occupy b*s worker-seconds. The server rounds both timestamps to 1 us.
    Include unreached capacity before launch and after drain as unleased time.
    """
    _positive(workers)
    sums = dict(build=0., reset=0., settle=0., simulation=0., first_connection=0.,
                service=0., gate=0., wait_and_ipc=0., other_episode=0.)
    spans = [[] for _ in range(workers)]
    queries = 0
    for row in rows:
        wid, meta = row["worker_id"], row["metadata"]
        src, sim = meta["robosched_service"], meta["robosched_sim"]
        span = meta["robosched_clock"]
        times = [span[k] for k in ("start", "request", "reply", "end")]
        if (type(wid) is not int or not 0 <= wid < workers
                or not all(map(isfinite, times)) or times != sorted(times)):
            raise ValueError("Invalid local worker interval")
        start, request, reply, end = times
        spans[wid].append((start, end))
        queries += _positive(src["queries"])
        service = src["queries"] * src["service_s"]
        gate = row["records"][0]["metrics"].get("sim_wait_s", 0.)
        waiting = meta["inference_wait_s"]
        setup = sim["build_s"] + sim["reset_s"] + src["settle_s"]
        # Old logs only identify the first request. Attribute the unobserved
        # connection interval to the residual in those logs.
        connect = request - span.get("ready", request)
        residual = end - start - setup - connect - waiting - src["sim_s"]
        components = dict(build=sim["build_s"], reset=sim["reset_s"], settle=src["settle_s"],
                          simulation=src["sim_s"], first_connection=connect, service=service,
                          gate=gate, wait_and_ipc=waiting - service - gate, other_episode=residual)
        if (request - start + 1e-6 < setup + connect or waiting + 1e-6 < reply - request
                or any(not isfinite(x) or x < -1e-6 for x in components.values())):
            raise ValueError("Inconsistent worker timing")
        for key, value in components.items():
            sums[key] += value
    for times in spans:
        times.sort()
        if any(a[1] > b[0] for a, b in zip(times, times[1:])):
            raise ValueError("Overlapping episodes on one worker")
    expected = clock.width * (clock.busy - clock.empty_share)
    if queries != clock.queries or abs(expected - sums["service"]) > 1.01e-6 * queries:
        raise ValueError("Worker and server disagree on occupied service time")
    sums["outside_episode"] = workers * clock.outer - sum(sums.values())
    if sums["outside_episode"] < -0.02 * workers:
        raise ValueError("Worker time exceeds the job capacity")
    return sums
