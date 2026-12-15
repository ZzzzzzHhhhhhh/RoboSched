"""Bounded, full-batch lookahead for an immutable policy.

The queue has one consumer. While that consumer executes a batch, arrivals
may reserve the next B entries in the selected order. There is no additional timeout and
no early commitment to half a batch. At most one future can exist. The two
callbacks must be safe to overlap, and preparation may only read inputs and
immutable metadata. In particular, it may not depend on model randomness.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class InputStages:
    prepare: Callable[[list[dict[str, Any]]], Any]
    execute: Callable[[Any], list[Any]]


class FullBatchAhead:
    def __init__(self, stages: InputStages, fifo, capacity, checkpoint, *, record=False):
        self.stages = stages
        self.fifo = fifo
        self.capacity = capacity
        self.checkpoint = checkpoint
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="input")
        self._computing = self._closed = False
        self._next = None
        self._previous_end = 0.0
        self._trace = deque(maxlen=20000) if record else None
        self._calls = self._ahead = 0
        self._overlap = self._prep = self._compute = 0.0

    def _prepare(self, batch):
        start = time.monotonic()
        if any(p.expected_checkpoint not in (None, self.checkpoint) for p in batch):
            raise RuntimeError("Stale request for a different policy checkpoint")
        data = self.stages.prepare([p.obs for p in batch])
        return data, start, time.monotonic()

    def _reserve(self):
        # Called under _lock. While _computing, the only queue reader is
        # inside execute(), so a concurrent consumer cannot shrink qsize.
        if (self._computing and not self._closed and self._next is None
                and self.fifo.qsize() >= self.capacity):
            batch = [self.fifo.get_nowait() for _ in range(self.capacity)]
            self._next = batch, self._pool.submit(self._prepare, batch)

    def put(self, request):
        with self._lock:
            if self._closed:
                request.error = "Input queue closed"
                request.event.set()
                return
            self.fifo.put(request)
            self._reserve()

    def take(self):
        """Called by the sole batch thread, before collecting ordinary requests."""
        with self._lock:
            value, self._next = self._next, None
            return value

    def run(self, batch, future):
        payload, start, ready = self._prepare(batch) if future is None else future.result()
        with self._lock:
            if self._closed:
                raise RuntimeError("Input queue closed")
            begin = time.monotonic()
            self._computing = True
            self._reserve()
        try:
            result = self.stages.execute(payload)
        finally:
            with self._lock:
                finish = time.monotonic()
                self._computing = False
                overlap = max(0., min(self._previous_end, ready) - start)
                self._calls += 1
                self._ahead += int(future is not None)
                self._overlap += overlap
                self._prep += ready - start
                self._compute += finish - begin
                self._previous_end = finish
                if self._trace is not None:
                    self._trace.append([round(start, 6), round(ready, 6), round(begin, 6),
                                        round(finish, 6), future is not None])
        return result

    def stats(self):
        with self._lock:
            return dict(calls=self._calls, reserved=self._ahead, prep_s=self._prep,
                        execute_s=self._compute, overlap_s=self._overlap,
                        timing=list(self._trace) if self._trace is not None else None)

    def close(self):
        with self._lock:
            self._closed = True
            pending = []
            if self._next is not None:
                batch, future = self._next
                future.cancel()
                self._next = None
                pending.extend(batch)
            while True:
                try:
                    request = self.fifo.get_nowait()
                except queue.Empty:
                    break
                if request is not None:
                    pending.append(request)
            for p in pending:
                p.error = "Input queue closed"
                p.event.set()
        self._pool.shutdown(wait=True, cancel_futures=True)
