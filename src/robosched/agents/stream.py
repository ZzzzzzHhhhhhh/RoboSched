"""Backpressured, in-process execution of live agent requests."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, Awaitable, Callable, Mapping
from dataclasses import dataclass

from .runtime import Job, Limits, Result, _Ready, _Runner, _count, _options, _together


@dataclass(frozen=True)
class StreamSummary:
    submitted: int
    delivered: int
    elapsed_ns: int
    peak_waiting: int
    peak_pending: int
    peak_active_clocks: int


async def serve(source: AsyncIterable[Job], consume: Callable[[Result], Awaitable[None]],
                limits: Limits = Limits(), *, slots: Mapping[str, int] | None = None,
                backlog: int = 64) -> StreamSummary:
    """Schedule jobs as they arrive. No manifest or model dependency.

    Bound queued jobs and never read ahead of a full backlog. Deliver
    results serially as sessions close. A slow sink applies backpressure.
    No completed traces are retained here. Keys are unique within this
    stream, so their set grows with submissions. Use a bounded stream
    lifetime and an external ledger for deduplication across restarts.

    On source, session or sink failure, cancel siblings, close the input
    iterator if it supports aclose(), and raise. Prior effects may already
    have occurred. Never replay an interrupted stream automatically.
    """
    slots = _options(limits, slots)
    _count("backlog", backlog, 1)
    if not callable(consume):
        raise TypeError("Expected an async result consumer")
    iterator = aiter(source)
    queue = _Ready((), slots, limits.live, limits.locality)
    credits = asyncio.Semaphore(backlog)
    output = asyncio.Lock()
    runtime = _Runner(limits)
    seen = set()
    available = asyncio.Event()
    waiting = peak = delivered = 0
    ended = False

    def notify():
        nonlocal available
        available.set()
        available = asyncio.Event()

    async def admit():
        nonlocal ended, waiting, peak
        while True:
            await credits.acquire()
            try:
                job = await anext(iterator)
            except StopAsyncIteration:
                ended = True
                notify()
                return
            if not isinstance(job, Job) or job.key in seen:
                raise ValueError("Expected a new, uniquely keyed Job")
            seen.add(job.key)
            queue.add(job)
            waiting += 1
            peak = max(peak, waiting)
            notify()

    async def worker():
        nonlocal delivered, waiting
        while True:
            job = queue.take()
            if job is None:
                if ended:
                    return
                await available.wait()
                continue
            waiting -= 1
            credits.release()
            try:
                result = await runtime.job(job)
            finally:
                queue.release(job)
                notify()
            async with output:
                await consume(result)
                delivered += 1
            del result, job

    try:
        await _together([asyncio.create_task(admit()),
                         *(asyncio.create_task(worker()) for _ in range(limits.live))])
    finally:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            await close()
    return StreamSummary(queue.arrivals, delivered, runtime.now(), peak,
                         runtime.gate.peak, runtime.clocks.peak)
