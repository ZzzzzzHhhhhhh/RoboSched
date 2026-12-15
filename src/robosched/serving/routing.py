"""Local selection among immutable replicas. Only queue counters cross processes.

Each synchronous worker opens an independent descriptor *after* any fork.
A short advisory lock protects reservations and arrival estimates. No lock
is held during networking, inference, simulation or image copies.
"""
from __future__ import annotations

import math
import mmap
import struct
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import median

_HEADER = struct.Struct("<8sIII")
_MAGIC = b"RSroute1"
_LANE = struct.Struct("<QQQdd")  # reservations, completions, last batch, finish, service
_SLOT = struct.Struct("<Id")     # one-based lane ID or zero, reservation time


def policy_devices(devices, gpu, replicas):
    """One policy per listed device, or the original same-device replicas."""
    if type(gpu) is not int or gpu < 0:
        raise ValueError("GPU index must be a nonnegative integer")
    if replicas is not None and (type(replicas) is not int or replicas <= 0):
        raise ValueError("Expected a positive replica count")
    if devices is None:
        return [gpu] * (replicas or 1)
    if (not devices or any(type(d) is not int or d < 0 for d in devices)
            or devices[0] != gpu or len(set(devices)) != len(devices)
            or (replicas is not None and len(devices) != replicas)):
        raise ValueError("List distinct policy devices starting with --gpu, one per replica")
    return list(devices)


def next_lane(queues, times, finished, ready, width, now, worker, window_s):
    """Minimize the estimated finish of one additional fixed-shape request.

    A newly opened partial batch is packable. After the collection window
    we price a busy call plus any queued waves. A tie favors filling an
    open batch, then the worker's home lane.
    """
    known = [s for s in times if s > 0]
    fallback = median(known or [1.0])
    # An early cold call can leave a replica looking slow forever. Send
    # one real queued request after prolonged inactivity to refresh it.
    # Never duplicate a request for exploration.
    expired = [i for i in ready if not queues[i] and finished[i] > 0
               and now - finished[i] > max(5.0, 24 * min(known or [1.0]))]
    if expired:
        return min(expired, key=lambda i: (finished[i], i))
    def score(i):
        service = times[i] or fallback
        n = len(queues[i])
        eta = service
        packable = False
        if n:
            age = max(0.0, now - max(finished[i], min(queues[i])))
            if n < width and age < min(window_s, 0.1 * service):
                packable = True
            else:
                # Assume up to B of the outstanding requests are in service.
                backlog = max(0, n - width)
                eta += max(0.0, service - age) + (backlog // width) * service
                packable = bool(backlog % width)
        return (eta, not packable, i != worker % len(queues), i)
    return min(ready, key=score)


class Reservations:
    """A private fixed-size per-sweep file. Incomplete attempts fail the final audit."""

    @staticmethod
    def create(path: Path, lanes: int, workers: int, width: int):
        if (any(type(n) is not int or n < 1 for n in (lanes, workers, width))
                or not 2 <= lanes <= workers):
            raise ValueError("Expected two or more replicas and at least one worker per replica")
        with path.open("xb") as f:
            f.write(_HEADER.pack(_MAGIC, lanes, workers, width))
            f.truncate(_HEADER.size + lanes * _LANE.size + workers * _SLOT.size)

    def __init__(self, path: Path):
        self.file = path.open("r+b", buffering=0)
        try:
            magic, self.lanes, self.workers, self.width = _HEADER.unpack(self.file.read(_HEADER.size))
            self.base = _HEADER.size + self.lanes * _LANE.size
            if (magic != _MAGIC or self.width < 1 or not 2 <= self.lanes <= self.workers
                    or self.base + self.workers * _SLOT.size != self.file.seek(0, 2)):
                raise ValueError("Invalid reservation table")
            self.data = mmap.mmap(self.file.fileno(), 0)
        except BaseException:
            self.file.close()
            raise

    @contextmanager
    def lock(self):
        import fcntl

        fcntl.flock(self.file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(self.file, fcntl.LOCK_UN)

    def _offset(self, worker):
        if type(worker) is not int or not 0 <= worker < self.workers:
            raise ValueError("Unknown simulator worker")
        return self.base + worker * _SLOT.size

    def _lane(self, i):
        return _HEADER.size + i * _LANE.size

    def reserve(self, worker, ready, window_s):
        offset = self._offset(worker)
        if (not ready or any(type(i) is not int or not 0 <= i < self.lanes for i in ready)
                or not math.isfinite(window_s) or window_s < 0):
            raise ValueError("Invalid policy selection")
        with self.lock():
            if _SLOT.unpack_from(self.data, offset)[0]:
                raise RuntimeError("This worker already holds a reservation")
            active = [[] for _ in range(self.lanes)]
            for lane, at in _SLOT.iter_unpack(self.data[self.base:]):
                if lane:
                    active[lane - 1].append(at)
            rows = [_LANE.unpack_from(self.data, self._lane(i)) for i in range(self.lanes)]
            now = time.monotonic()
            lane = next_lane(active, [r[4] for r in rows], [r[3] for r in rows],
                             ready, self.width, now, worker, window_s)
            a, *rest = rows[lane]
            _LANE.pack_into(self.data, self._lane(lane), a + 1, *rest)
            _SLOT.pack_into(self.data, offset, lane + 1, now)
        return lane

    def release(self, worker, lane, response):
        offset = self._offset(worker)
        with self.lock():
            if not 0 <= lane < self.lanes or _SLOT.unpack_from(self.data, offset)[0] != lane + 1:
                raise RuntimeError("Unmatched policy reservation")
            _SLOT.pack_into(self.data, offset, 0, 0.0)
            if response is None:
                return  # Failed request. The missing completion remains visible.
            issued, done, last, when, service = _LANE.unpack_from(self.data, self._lane(lane))
            batch, dt = response["batch_id"], response["service_s"]
            if type(batch) is not int or batch < 1 or not math.isfinite(dt) or dt <= 0:
                raise ValueError("Invalid policy feedback")
            if batch > last:
                # Account for a batch only once, independent of reply order or size.
                now = time.monotonic()
                service = 0.8 * service + 0.2 * dt if last and now - when <= max(5., 24*dt) else dt
                last, when = batch, now
            _LANE.pack_into(self.data, self._lane(lane), issued, done + 1, last, when, service)

    def summary(self):
        with self.lock():
            if any(lane for lane, _ in _SLOT.iter_unpack(self.data[self.base:])):
                raise RuntimeError("Outstanding policy reservations")
            rows = [_LANE.unpack_from(self.data, self._lane(i)) for i in range(self.lanes)]
            if any(a != b for a, b, *_ in rows):
                raise RuntimeError("A request was lost or failed")
            return [dict(requests=a, last_batch=b, estimate_s=s) for a, _, b, _, s in rows]

    def close(self):
        self.data.close()
        self.file.close()


class RoutedClient:
    """Keep images on the direct client-to-replica path, even when changing devices."""

    def __init__(self, path, sockets, worker, checkpoint, window_s, startup_timeout_s):
        self.book = Reservations(path)
        if len(sockets) != self.book.lanes or not checkpoint:
            self.book.close()
            raise ValueError("A socket is required per replica of the fixed checkpoint")
        self.sockets = sockets
        self.worker = worker
        self.checkpoint = str(checkpoint)
        self.window_s = window_s
        self.clients = {}
        self.ready = set()
        self.deadline = time.monotonic() + startup_timeout_s
        self.failed = path.parent / "failed"

    def reload_checkpoint(self, checkpoint_path):
        if str(checkpoint_path) != self.checkpoint:
            raise ValueError("Routing requires one immutable checkpoint")
        return {"ok": True, "skipped": True}

    def act(self, obs, *, expected_checkpoint, **kwargs):
        from .microbatch import MicroBatchPolicyClient

        if str(expected_checkpoint) != self.checkpoint or kwargs.get("sim_turn") is not None:
            raise ValueError("Invalid checkpoint or simulation window on the shared queue")
        if len(self.ready) < len(self.sockets):
            while True:
                for i, path in enumerate(self.sockets):
                    if i in self.ready or not path.exists():
                        continue
                    # The socket may be bound a few microseconds before listen().
                    try:
                        self.clients[i] = MicroBatchPolicyClient(path, timeout_s=180.0)
                    except (FileNotFoundError, ConnectionRefusedError):
                        continue
                    self.ready.add(i)
                if self.ready:
                    break
                if self.failed.exists() or time.monotonic() >= self.deadline:
                    raise RuntimeError("No policy server became available")
                time.sleep(0.025)
        lane = self.book.reserve(self.worker, self.ready, self.window_s)
        reply = None
        try:
            reply = self.clients[lane].act(obs, expected_checkpoint=expected_checkpoint, **kwargs)
            reply["replica"] = lane
            return reply
        finally:
            self.book.release(self.worker, lane, reply)

    def close(self):
        try:
            for client in self.clients.values():
                client.close()
        finally:
            self.book.close()

