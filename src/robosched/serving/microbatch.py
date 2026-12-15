"""Local dynamic micro-batching policy server and client (pure stdlib core).

Enables two-line drop-in integration for ANY PyTorch / JAX / ONNX VLA policy without
Docker, Ray, or third-party RPC dependencies:

    from robosched.serving import serve_policy
    serve_policy(my_act_batch_fn, socket_path="/tmp/vla.sock", max_batch_size=12)

Key design properties for visual embodied-AI evaluation:
1. RGB frames move through reusable shared-memory slots. The client copies in
   and the server takes a snapshot before the client can reuse the slot.
2. The ordinary collection window has a configurable timeout (default 3ms).
   An optional closed-loop policy can wait longer if a whole call can be saved.
3. Hot checkpoint reload (`op="reload"`): lets RoboSched's Continuous Sweep keep all
   simulator workers warm across checkpoints while swapping only policy weights.
4. Built-in batch-size telemetry (`op="stats"`): tracks B(t) distribution and latency
   percentiles for diagnosing tail batch collapse.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import socket
import struct
import threading
import time
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from pathlib import Path
from statistics import median
from typing import Any, Callable

from robosched.core.return_schedule import fastest_period

from .ahead import FullBatchAhead, InputStages
from .remaining import RemainingQueue
from .turns import SimulationWindow

_HDR = struct.Struct("!I")


class ServiceCPU:
    """CPU time and preemptions of the batch thread *inside* the service span.

    Other threads, input lookahead and client work are excluded. The wall
    residual includes I/O, synchronization and scheduling delays. It is
    neither GPU work nor a direct measure of time waiting for a CPU.
    """
    def __init__(self):
        try:
            import resource

            self._usage = resource.getrusage
            self._scope = resource.RUSAGE_THREAD
        except (ImportError, AttributeError):
            self._usage = None
        self.calls = self.ns = self.voluntary = self.involuntary = 0
        self.nice = None

    def sample(self):
        other = self._usage(self._scope) if self._usage else None
        return time.thread_time_ns(), other

    def record(self, start, end):
        self.calls += 1
        self.ns += end[0] - start[0]
        if self._usage:
            self.voluntary += end[1].ru_nvcsw - start[1].ru_nvcsw
            self.involuntary += end[1].ru_nivcsw - start[1].ru_nivcsw
        if self.calls == 1 and hasattr(os, "getpriority"):
            self.nice = os.getpriority(os.PRIO_PROCESS, 0)

    def stats(self):
        return dict(calls=self.calls, cpu_ns=self.ns, nice=self.nice,
                    voluntary=self.voluntary if self._usage else None,
                    involuntary=self.involuntary if self._usage else None)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _send_msg(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload).encode("utf-8")
    sock.sendall(_HDR.pack(len(raw)) + raw)


def _recv_msg(sock: socket.socket) -> dict[str, Any]:
    hdr = _recv_exact(sock, _HDR.size)
    (length,) = _HDR.unpack(hdr)
    raw = _recv_exact(sock, length)
    return json.loads(raw.decode("utf-8"))


def _json_digest(value: Any) -> bytes:
    raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).digest()


def _request_digest(obs: dict, frames: dict) -> str:
    """Hash the logical request, independent of socket IDs, SHM slots and batch order."""
    stream = hashlib.sha256(_json_digest(obs))
    for key, frame in sorted(frames.items()):
        view = memoryview(frame).cast("B")
        shape = list(getattr(frame, "shape", [len(view)]))
        dtype = str(getattr(frame, "dtype", "uint8"))
        stream.update(_json_digest([key, shape, dtype, len(view)]))
        stream.update(view)
    return stream.hexdigest()


def _maybe_numpy_view(mem_view: memoryview, shape: list[int], dtype: str) -> Any:
    """Return a zero-copy numpy ndarray if numpy is installed, else raw memoryview."""
    try:
        import numpy as np  # type: ignore

        return np.frombuffer(mem_view, dtype=np.dtype(dtype)).reshape(tuple(shape))
    except ImportError:
        return mem_view


@dataclass
class _PendingRequest:
    obs: dict[str, Any]
    event: threading.Event = field(default_factory=threading.Event)
    response: dict[str, Any] | None = None
    error: str | None = None
    client: object = field(default_factory=object)
    arrived: float = field(default_factory=time.monotonic)
    expected_checkpoint: str | None = None
    progress: tuple | list | None = None


class ReturnWindow:
    """Predict the next request of each closed-loop client in the batch thread.

    Learn time *outside* the server from response to next arrival. Keep the
    oldest request's deadline fixed and bound waiting by a fraction of a
    measured batch service time. Soft estimates never affect batch contents,
    checkpoint identity or canonical tensor sizes.
    """

    def __init__(self):
        self.service_s = None
        self.gaps = deque(maxlen=64)
        self.gap_samples = 0
        self.replies = {}

    def observe(self, batch, start, finish):
        dt = max(0.0, finish - start)
        self.service_s = dt if self.service_s is None else 0.8 * self.service_s + 0.2 * dt
        # Bound memory on reconnects. Forgetting a hint merely disables waits.
        self.replies = {k: v for k, v in self.replies.items() if finish - v[0] < 10.0}
        for req in batch:
            prev = self.replies.get(req.client)
            episode = req.obs.get("episode_key")
            cadence = None
            if prev and prev[1] == episode:
                gap = req.arrived - prev[0]
                if 0 < gap < 10:
                    self.gaps.append(gap)
                    self.gap_samples += 1
                    cadence = gap if prev[2] is None else 0.65 * prev[2] + 0.35 * gap
            self.replies[req.client] = (finish, episode, cadence)

    def deadline(self, batch, opened, limit):
        hard = min(opened, batch[0].arrived) + limit
        if self.service_s is None or len(self.gaps) < 3:
            return min(hard, opened + 0.015)
        occupied = {r.client for r in batch}
        cap = min(hard, opened + self.service_s * 0.45)
        typical = median(self.gaps)
        margin = min(0.030, typical * 0.15)
        deadline = min(cap, opened + 0.003)
        for key, (sent, _, gap) in self.replies.items():
            if key in occupied:
                continue
            eta = sent + (gap or typical)
            if opened - margin <= eta <= cap + margin:
                deadline = max(deadline, min(cap, max(eta, opened) + margin))
        return deadline


class ServiceWindow(ReturnWindow):
    """Buy additional batch slots only when their estimated service share pays for waiting.

    A recomputation only uses past, same-episode round trips. The hard bound
    is relative to the oldest request, including time queued behind inference.
    An approximate cost of one slot is service / capacity. Late clients and
    those in the current batch must not contribute phantom future requests.
    """

    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity
        self._ordered = []

    def observe(self, batch, start, finish):
        super().observe(batch, start, finish)
        self._ordered = sorted(self.gaps)

    def deadline(self, batch, opened, limit):
        hard = min(opened, batch[0].arrived) + limit
        if self.service_s is None or len(self._ordered) < 8:
            return super().deadline(batch, opened, limit)
        now = max(opened, batch[-1].arrived)
        missing = self.capacity - len(batch)
        if hard <= now or missing <= 0:
            return min(hard, now)
        occupied = {r.client for r in batch}
        gaps = self._ordered
        # Estimate residual time from the conditional empirical distribution
        # given that each unserved client has not yet returned.
        ages = []
        for key, (sent, _, _) in self.replies.items():
            if key in occupied:
                continue
            age = max(0.0, now - sent)
            idx = bisect_right(gaps, age)
            if idx < len(gaps):
                ages.append((age, idx))
        if not ages:
            return now
        unit = self.service_s / self.capacity
        # A conservative fixed grid bounds planning work even in a long tail.
        best, end = 0.0, now
        budget = min(hard - now, unit * min(len(ages), missing))
        for i in range(1, 9):
            delay = budget * i / 8
            expected = sum(
                (bisect_right(gaps, age + delay) - idx) / (len(gaps) - idx)
                for age, idx in ages
            )
            gain = unit * min(missing, expected) - delay
            if gain > best:
                best, end = gain, now + delay
        return min(hard, end)


class CycleWindow(ReturnWindow):
    """Wait for a group of returning simulators when it can remove a whole call.

    With n known live clients, B slots and w requests in hand, sending now
    takes 1+ceil((n-w)/B) calls to serve everyone once. Holding until at least
    n-(ceil(n/B)-1)*B clients are ready can reduce this to ceil(n/B).
    This local calculation ignores future episode completions. A separate
    cap relative to *opening* a batch limits time spent intentionally idle.
    """

    def __init__(self, capacity, extra_s):
        super().__init__()
        self.capacity = capacity
        self.extra_s = extra_s
        self.services = deque(maxlen=32)
        self.joined = self.extended = self.ends = 0
        self.opened = None

    def observe(self, batch, start, finish):
        super().observe(batch, start, finish)
        self.services.append(finish - start)
        if self.opened is not None and len(batch) >= self.target:
            self.joined += 1
        self.opened = None

    def forget(self, client):
        if self.replies.pop(client, None) is not None:
            self.ends += 1

    def deadline(self, batch, opened, limit):
        fallback = super().deadline(batch, opened, limit)
        w, width = len(batch), self.capacity
        if w >= width or len(self.gaps) < 4 or len(self.services) < 2:
            return fallback
        service = median(self.services)
        if service <= 0:
            return fallback
        # Estimate only from same-episode trips, ignoring very stale sockets.
        gaps = sorted(self.gaps)
        typical = gaps[len(gaps)//2]
        high = gaps[3*len(gaps)//4]
        slack = min(0.10*service, max(0.005, 0.15*typical, high - typical))
        occupied = {r.client for r in batch}
        returns = []
        for client, (sent, _, cadence) in self.replies.items():
            if client in occupied:
                continue
            eta = sent + (0.5*high + 0.5*(cadence or high)) + slack
            if eta >= opened - slack:
                returns.append(eta)
        n = w + len(returns)
        calls = (n + width - 1)//width
        target = n - (calls - 1)*width
        if w >= target or typical >= calls*service:
            return fallback
        # Do not pay for only part of the missing group. If all clients fit
        # into one batch, this also repairs two alternating partial batches.
        end = sorted(returns)[target - w - 1]
        cap = opened + min(self.extra_s, service*(0.85 if calls == 1 else 0.40))
        if end > cap or end <= max(opened, fallback):
            return fallback
        if self.opened != opened:
            self.extended += 1
            self.opened = opened
            self.target = target
        return end


class PeriodWindow(CycleWindow):
    """Use the two periodic rates to decide whether to extend ordinary collection.

    Counts and timings here are predictions. They never change request order,
    client eligibility, the action cadence or the canonical model shape.
    """

    def __init__(self, capacity, extra_s):
        super().__init__(capacity, extra_s)
        self.short = self.long = self.sufficient = 0
        self._counted = None

    def deadline(self, batch, opened, limit):
        fallback = ReturnWindow.deadline(self, batch, opened, limit)
        w, width = len(batch), self.capacity
        if w >= width or len(self.gaps) < 4 or len(self.services) < 2:
            return fallback
        service = median(self.services)
        if service <= 0:
            return fallback
        gaps = sorted(self.gaps)
        gap = gaps[len(gaps)//2]
        scatter = max(0.0, gaps[3*len(gaps)//4] - gap)
        margin = min(0.12 * service, max(0.003, gap * 0.15, scatter))
        occupied = {r.client for r in batch}
        # Exclude active connections that are in long resets. An explicit
        # episode_end also removes finished clients during collection.
        returns = []
        for key, (sent, _, cadence) in self.replies.items():
            if key in occupied:
                continue
            eta = sent + (0.5 * gap + 0.5 * (cadence or gap))
            if eta + max(3 * margin, gap) >= opened:
                returns.append(max(eta, opened) + margin)
        clients = w + len(returns)
        s = max(1, round(service * 1e6))
        g = max(0, round(gap * 1e6))
        model = fastest_period(clients, width, s, g)
        d = s + g
        m = d // s
        # A short period has m starts. Sending w now leaves (m-1)*B
        # other positions. Only wait when this loses useful capacity.
        target = model.requests - (m - 1) * width
        if self._counted != opened:
            self._counted = opened
            if not model.pause:
                self.long += 1
            elif w >= target:
                self.sufficient += 1
            else:
                self.short += 1
        if not model.pause or w >= target:
            return fallback
        # Price the best competing rate if this short batch recurs. The
        # normal pause is already included in the short period. Only charge
        # enough *additional* waiting to break even against the alternative.
        immediate = min(clients, (m - 1) * width + w) / d
        continuous = min(clients, (m + 1) * width) / ((m + 1) * s)
        slack = max(0.0, model.requests / max(immediate, continuous) - d)
        cap = opened + min(self.extra_s, 0.9 * service, (d - m*s + slack) / 1e6)
        end = sorted(returns)[target - w - 1]
        if end > cap or end <= max(opened, fallback):
            return fallback
        if self.opened != opened:
            self.extended += 1
            self.opened = opened
            self.target = target
        return end


class MicroBatchPolicyServer:
    """Unix-domain-socket + POSIX-SHM dynamic micro-batching inference server."""

    def __init__(
        self,
        act_batch_fn: Callable[[list[dict[str, Any]]], list[Any]],
        *,
        socket_path: str | Path,
        max_batch_size: int = 12,
        max_wait_ms: float = 3.0,
        reload_fn: Callable[[str], None] | None = None,
        canonical_batch: bool = False,
        initial_checkpoint: str | None = None,
        adaptive_wait: bool = False,
        bucket_key_fn: Callable[[dict[str, Any]], Any] | None = None,
        service_wait: bool = False,
        record_timing: bool = False,
        cycle_wait_ms: float = 0.0,
        period_wait_ms: float = 0.0,
        sim_slots: int = 0,
        sim_order: str = "fcfs",
        input_stages: InputStages | None = None,
        batch_order: str = "fifo",
        episode_count: int = 0,
        order_workers: int = 0,
    ) -> None:
        self.act_batch_fn = act_batch_fn
        self.socket_path = Path(socket_path)
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_wait_s = max(0.0001, float(max_wait_ms) / 1000.0)
        self.reload_fn = reload_fn
        self.canonical_batch = bool(canonical_batch)
        self.bucket_key_fn = bucket_key_fn
        self._window = ReturnWindow() if adaptive_wait else None
        if service_wait:
            if not adaptive_wait or bucket_key_fn is not None:
                raise ValueError("Service waits require adaptive waits and one eligible request class")
            self._window = ServiceWindow(self.max_batch_size)
        if (not 0.0 <= cycle_wait_ms <= 5000 or not 0.0 <= period_wait_ms <= 5000
                or (cycle_wait_ms and period_wait_ms)):
            raise ValueError("Use at most one valid cycle or period collection cap")
        if cycle_wait_ms or period_wait_ms:
            if not adaptive_wait or service_wait or bucket_key_fn is not None:
                raise ValueError("Cycle waits require one class, adaptive waits and no service waits")
            kind = PeriodWindow if period_wait_ms else CycleWindow
            self._window = kind(self.max_batch_size, (period_wait_ms or cycle_wait_ms)/1000.0)
        self._cycle_wait_ms = cycle_wait_ms
        self._period_wait_ms = period_wait_ms
        if (type(sim_slots) is not int or sim_slots < 0 or (not sim_slots and sim_order != "fcfs")
                or (sim_slots and (cycle_wait_ms or period_wait_ms or bucket_key_fn is not None or service_wait))):
            raise ValueError("Simulation slots require a single request class and ordinary collection")
        self._turns = SimulationWindow(sim_slots, sim_order, self.max_batch_size) if sim_slots else None
        self._timing = deque(maxlen=20000) if record_timing else None
        self._batch_cpu = ServiceCPU() if record_timing and hasattr(time, "thread_time_ns") else None
        self._collect_s = 0.0
        self._prediction_batches = 0

        if (batch_order != "fifo" and (not initial_checkpoint or sim_slots or bucket_key_fn is not None)
                or batch_order == "fifo" and episode_count or batch_order != "slots" and order_workers):
            raise ValueError("Remaining-work ordering requires one class and a fixed policy")
        self._priority = (RemainingQueue(batch_order, episode_count, order_workers)
                          if batch_order != "fifo" else None)
        self._req_queue: queue.Queue[_PendingRequest | None] = self._priority or queue.Queue()
        if input_stages and (not initial_checkpoint or bucket_key_fn or canonical_batch or sim_slots):
            raise ValueError("Input overlap requires one checkpoint, one class and adapter-owned padding")
        self._ahead = (FullBatchAhead(input_stages, self._req_queue, self.max_batch_size,
                                      initial_checkpoint, record=record_timing)
                       if input_stages is not None else None)
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._shm_cache: dict[str, shared_memory.SharedMemory] = {}
        self._shm_lock = threading.Lock()
        self._model_lock = threading.Lock()

        self._stats_lock = threading.Lock()
        self._active_clients = 0
        self._batches = 0
        self._requests = 0
        self._padded_slots = 0
        self._max_seen_batch = 0
        self._batch_hist: dict[int, int] = {}
        self._infer_ms: list[float] = []
        self._reloads = 0
        self._reload_ms_total = 0.0
        self._current_checkpoint: str | None = initial_checkpoint

        self._batch_thread: threading.Thread | None = None
        self._accept_thread: threading.Thread | None = None

    def _get_shm(self, name: str) -> shared_memory.SharedMemory:
        with self._shm_lock:
            shm = self._shm_cache.get(name)
            if shm is None:
                # The stand-alone SIPB server and its clients have independent
                # resource trackers. Only the client owns/unlinks the segment.
                if os.environ.get("ROBOSCHED_EXTERNAL_SHM") == "1" and os.name == "posix":
                    import sys
                    if sys.version_info >= (3, 13):
                        shm = shared_memory.SharedMemory(name=name, create=False, track=False)
                    else:
                        from multiprocessing import resource_tracker
                        shm = shared_memory.SharedMemory(name=name, create=False)
                        resource_tracker.unregister(shm._name, "shared_memory")
                else:
                    shm = shared_memory.SharedMemory(name=name, create=False)
                self._shm_cache[name] = shm
            return shm

    def _materialize_obs(self, req: dict[str, Any]) -> dict[str, Any]:
        obs = dict(req.get("obs") or {})
        shm_frames = req.get("shm_frames") or {}
        if shm_frames:
            frames: dict[str, Any] = {}
            for key, desc in shm_frames.items():
                shm = self._get_shm(str(desc["name"]))
                nbytes = int(desc["nbytes"])
                view = shm.buf[:nbytes]
                shape = [int(x) for x in desc["shape"]]
                dtype = str(desc.get("dtype", "uint8"))
                # Copy into a compact contiguous array/bytes before returning to client
                # so the worker can safely overwrite its SHM slot on the next step.
                arr_or_view = _maybe_numpy_view(view, shape, dtype)
                frames[key] = arr_or_view.copy() if hasattr(arr_or_view, "copy") else bytes(view)
            obs["frames"] = frames
        return obs

    def _batch_loop(self) -> None:
        deferred: list[_PendingRequest] = []
        while not self._stop.is_set():
            ready = self._ahead.take() if self._ahead else None
            if ready:
                first = ready[0][0]
            elif deferred:
                first = deferred.pop(0)
            else:
                try:
                    first = self._req_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
            if first is None:
                return

            key_fn = self.bucket_key_fn
            bucket_key = key_fn(first.obs) if key_fn is not None else None
            batch = ready[0] if ready else [first]
            with self._stats_lock:
                # Fire immediately once all currently connected clients (or max_batch_size) submit!
                active_c = max(1, self._active_clients)
                target_b = min(self.max_batch_size, active_c)

            if key_fn is not None and deferred:
                keep: list[_PendingRequest] = []
                for item in deferred:
                    if len(batch) < target_b and key_fn(item.obs) == bucket_key:
                        batch.append(item)
                    else:
                        keep.append(item)
                deferred = keep

            opened = time.monotonic()
            predicted = False
            deadline = opened + self.max_wait_s
            while len(batch) < target_b:
                if len(batch) + len(deferred) >= active_c:
                    break
                if self._window is not None:
                    try:
                        nxt = self._req_queue.get_nowait()
                    except queue.Empty:
                        predicted = len(self._window.gaps) >= 3
                        if isinstance(self._window, CycleWindow):
                            with self._stats_lock:  # paired with episode_end and disconnect
                                deadline = self._window.deadline(batch, opened, self.max_wait_s)
                        else:
                            deadline = self._window.deadline(batch, opened, self.max_wait_s)
                    else:
                        if nxt is None:
                            self._stop.set()
                            break
                        if key_fn is not None and key_fn(nxt.obs) != bucket_key:
                            deferred.append(nxt)
                            continue
                        batch.append(nxt)
                        continue
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                try:
                    nxt = self._req_queue.get(timeout=min(rem, 0.005))
                except queue.Empty:
                    continue
                if nxt is None:
                    self._stop.set()
                    break
                if key_fn is not None and key_fn(nxt.obs) != bucket_key:
                    deferred.append(nxt)
                    continue
                batch.append(nxt)

            t0 = time.monotonic()
            try:
                if self._batch_cpu:
                    cpu_begin = self._batch_cpu.sample()
                real_b = len(batch)
                obs_list = [p.obs for p in batch]
                pad_n = (self.max_batch_size - real_b) if (self.canonical_batch and real_b < self.max_batch_size) else 0
                if pad_n > 0:
                    obs_list.extend([obs_list[0]] * pad_n)
                with self._model_lock:
                    # A request can wait in the queue across a model reload.
                    # Validate at execution, not when the socket first receives it.
                    if any(p.expected_checkpoint is not None and
                           p.expected_checkpoint != self._current_checkpoint for p in batch):
                        raise RuntimeError("Stale request for a different policy checkpoint")
                    if self._ahead:
                        outputs = self._ahead.run(batch, ready[1] if ready else None)
                    else:
                        outputs = self.act_batch_fn(obs_list)
                expected_n = real_b + pad_n
                if len(outputs) != expected_n:
                    raise RuntimeError(
                        f"act_batch_fn returned {len(outputs)} outputs for batch of {expected_n}"
                    )
                outputs = outputs[:real_b]
                if self._batch_cpu:
                    cpu_end = self._batch_cpu.sample()
                finish = time.monotonic()
                dt_ms = (finish - t0) * 1000.0
                b_len = real_b
                with self._stats_lock:
                    # Update before releasing the waiting clients. The first
                    # request of a new episode must never train its return gap.
                    if self._window is not None:
                        self._window.observe(batch, t0, finish)
                        self._prediction_batches += int(predicted)
                    self._collect_s += t0 - opened
                    if self._timing is not None:
                        self._timing.append([round(first.arrived, 6), round(opened, 6),
                                             round(t0, 6), round(finish, 6), b_len])
                    if self._batch_cpu:
                        self._batch_cpu.record(cpu_begin, cpu_end)
                    self._batches += 1
                    batch_id = self._batches
                    self._requests += b_len
                    self._padded_slots += pad_n
                    self._max_seen_batch = max(self._max_seen_batch, b_len)
                    self._batch_hist[b_len] = self._batch_hist.get(b_len, 0) + 1
                    self._infer_ms.append(dt_ms)
                    if len(self._infer_ms) > 2000:
                        self._infer_ms.pop(0)
                for p, out in zip(batch, outputs):
                    p.response = {
                        "ok": True,
                        "action": out,
                        "batch_id": batch_id,
                        "batch_size": b_len,
                        "service_s": finish - t0,
                        "canonical_batch_size": expected_n,
                    }
                    if self._turns is None:
                        p.event.set()
                if self._turns is not None:
                    self._turns.complete_batch(batch, finish - t0)
            except Exception as exc:
                err_s = str(exc)
                for p in batch:
                    p.error = err_s
                    p.event.set()

    def _handle_client(self, conn: socket.socket) -> None:
        client = object()
        with self._stats_lock:
            self._active_clients += 1
        try:
            while not self._stop.is_set():
                try:
                    req = _recv_msg(conn)
                except EOFError:
                    break
                op = req.get("op", "act")
                if op == "act":
                    if self._turns is not None:
                        try:
                            self._turns.arrive(client, req.get("sim_turn"))
                        except ValueError as exc:
                            _send_msg(conn, {"ok": False, "error": str(exc)})
                            break
                    obs = self._materialize_obs(req)
                    if "_robosched_tensor_sha256" in obs:
                        _send_msg(conn, {"ok": False, "error": "Reserved observation key"})
                        break
                    proof = None
                    if req.get("audit_exchange"):
                        try:
                            # Hash before the adapter has a chance to edit the observation.
                            proof = _request_digest(
                                {k: v for k, v in obs.items() if k != "frames"}, obs.get("frames", {})
                            )
                        except (TypeError, ValueError) as exc:
                            _send_msg(conn, {"ok": False, "error": str(exc)})
                            break
                    pending = _PendingRequest(
                        obs=obs, client=client, expected_checkpoint=req.get("expected_checkpoint"),
                        progress=req.get("sim_turn")
                    )
                    if ((self._ahead or self._priority)
                            and pending.expected_checkpoint not in (None, self._current_checkpoint)):
                        _send_msg(conn, {"ok": False, "error": "Stale request for a different policy checkpoint"})
                        continue
                    try:
                        if self._ahead:
                            self._ahead.put(pending)
                        else:
                            self._req_queue.put(pending)
                    except ValueError as exc:
                        _send_msg(conn, {"ok": False, "error": str(exc)})
                        break
                    pending.event.wait()
                    if pending.error is not None:
                        _send_msg(conn, {"ok": False, "error": pending.error})
                        if self._turns is not None:
                            break
                    else:
                        response = pending.response or {"ok": True, "action": None}
                        if proof is not None:
                            try:
                                chunk = _json_digest(response["action"]).hex()
                            except (TypeError, ValueError) as exc:
                                _send_msg(conn, {"ok": False, "error": str(exc)})
                                break
                            response["exchange"] = {"inputs": proof, "chunks": chunk}
                            if "_robosched_tensor_sha256" in obs:
                                response["model_input"] = obs["_robosched_tensor_sha256"]
                        _send_msg(conn, response)
                elif op == "episode_end":
                    if self._priority is not None:
                        try:
                            self._priority.end(client)
                        except ValueError as exc:
                            _send_msg(conn, {"ok": False, "error": str(exc)})
                            break
                    if self._turns is not None:
                        try:
                            self._turns.end(client)
                        except ValueError as exc:
                            _send_msg(conn, {"ok": False, "error": str(exc)})
                            break
                    with self._stats_lock:
                        if isinstance(self._window, CycleWindow):
                            self._window.forget(client)
                    _send_msg(conn, {"ok": True})
                elif op == "reload":
                    ckpt = str(req.get("checkpoint", ""))
                    force = bool(req.get("force", False))
                    if self._priority is not None and (force or ckpt != self._current_checkpoint):
                        _send_msg(conn, {"ok": False, "error": "Remaining-work order uses a fixed checkpoint"})
                        continue
                    if self._ahead and (force or ckpt != self._current_checkpoint):
                        _send_msg(conn, {"ok": False, "error": "Input overlap uses a fixed checkpoint"})
                        continue
                    if self._turns is not None and (force or ckpt != self._current_checkpoint):
                        _send_msg(conn, {"ok": False, "error": "A simulation window uses a fixed checkpoint"})
                        continue
                    skipped = False
                    dt_s = 0.0
                    with self._model_lock:
                        if not force and ckpt == self._current_checkpoint:
                            skipped = True
                        else:
                            if self.reload_fn is not None:
                                t0 = time.perf_counter()
                                self.reload_fn(ckpt)
                                dt_s = time.perf_counter() - t0
                            with self._stats_lock:
                                self._reloads += 1
                                self._reload_ms_total += dt_s * 1000.0
                                self._current_checkpoint = ckpt
                    _send_msg(
                        conn,
                        {
                            "ok": True,
                            "checkpoint": ckpt,
                            "reload_s": round(dt_s, 4),
                            "skipped": skipped,
                        },
                    )
                elif op == "stats":
                    _send_msg(conn, {"ok": True, "stats": self.stats()})
                elif op == "ping":
                    _send_msg(conn, {"ok": True, "pong": True})
                else:
                    _send_msg(conn, {"ok": False, "error": f"unknown op {op!r}"})
        finally:
            if self._turns is not None:
                self._turns.end(client, disconnected=True)
            if self._priority is not None:
                self._priority.end(client, disconnected=True)
            try:
                conn.close()
            except Exception:
                pass
            with self._stats_lock:
                if isinstance(self._window, CycleWindow):
                    self._window.forget(client)
                self._active_clients = max(0, self._active_clients - 1)

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            th = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
            th.start()

    def start(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            self.socket_path.unlink()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(self.socket_path))
        self._sock.listen(128)
        self._sock.settimeout(0.2)

        self._batch_thread = threading.Thread(target=self._batch_loop, daemon=True)
        self._batch_thread.start()
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._ahead:
            self._ahead.close()
        if self._turns is not None:
            self._turns.close()
        self._req_queue.put(None)
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=3.0)
        if self._batch_thread is not None:
            self._batch_thread.join(timeout=3.0)
        with self._shm_lock:
            for shm in self._shm_cache.values():
                try:
                    shm.close()
                except Exception:
                    pass
            self._shm_cache.clear()
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            ms = sorted(self._infer_ms)
            mean_ms = sum(ms) / len(ms) if ms else 0.0
            p95_ms = ms[int(0.95 * (len(ms) - 1))] if ms else 0.0
            return {
                "batches": self._batches,
                **({"batch_cpu": self._batch_cpu.stats()} if self._batch_cpu else {}),
                **({"input_stages": self._ahead.stats()} if self._ahead else {}),
                **({"request_order": self._priority.stats()} if self._priority is not None else {}),
                "adaptive_wait": self._window is not None,
                "service_wait": isinstance(self._window, ServiceWindow),
                "cycle_wait_ms": self._cycle_wait_ms,
                "period_wait_ms": self._period_wait_ms,
                **({"period_may_wait": self._window.short, "period_continuous": self._window.long,
                    "period_sufficient": self._window.sufficient} if isinstance(self._window, PeriodWindow) else {}),
                **({"simulation_window": self._turns.stats()} if self._turns is not None else {}),
                **({"cycle_extended": self._window.extended, "cycle_joined": self._window.joined,
                    "cycle_ends": self._window.ends} if isinstance(self._window, CycleWindow) else {}),
                **({"batch_timing": list(self._timing)} if self._timing is not None else {}),
                "collect_s": round(self._collect_s, 5),
                "gap_samples": self._window.gap_samples if self._window else 0,
                "prediction_batches": self._prediction_batches,
                "slot_utilization": round(self._requests / max(1, self._batches * self.max_batch_size), 5),
                "requests": self._requests,
                "padded_slots": self._padded_slots,
                "canonical_batch": self.canonical_batch,
                "avg_batch_size": round(self._requests / max(1, self._batches), 3),
                "max_batch_size_seen": self._max_seen_batch,
                "active_clients": self._active_clients,
                "batch_histogram": dict(sorted(self._batch_hist.items())),
                "mean_infer_ms": round(mean_ms, 3),
                "p95_infer_ms": round(p95_ms, 3),
                "reloads": self._reloads,
                "reload_ms_total": round(self._reload_ms_total, 2),
                "current_checkpoint": self._current_checkpoint,
            }


class MicroBatchPolicyClient:
    """Shared-memory client talking to a local MicroBatchPolicyServer."""

    def __init__(self, socket_path: str | Path, *, timeout_s: float = 60.0) -> None:
        self.socket_path = Path(socket_path)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.settimeout(float(timeout_s))
        try:
            self._sock.connect(str(self.socket_path))
        except OSError:
            self._sock.close()
            raise
        self._shms: dict[str, tuple[shared_memory.SharedMemory, int]] = {}
        self._closed = False

    def _ensure_shm(self, key: str, nbytes: int) -> shared_memory.SharedMemory:
        existing = self._shms.get(key)
        if existing is not None and existing[1] >= nbytes:
            return existing[0]
        if existing is not None:
            try:
                existing[0].close()
                existing[0].unlink()
            except Exception:
                pass
        shm = shared_memory.SharedMemory(create=True, size=max(64, nbytes))
        self._shms[key] = (shm, shm.size)
        return shm

    def act(
        self,
        obs: dict[str, Any] | None = None,
        *,
        frames: dict[str, Any] | None = None,
        expected_checkpoint: str | Path | None = None,
        sim_turn: tuple[str, int, int] | tuple[str, int, int, str] | None = None,
        audit_exchange: bool = False,
    ) -> dict[str, Any]:
        """Submit one observation. Optional round-trip checks require finite JSON and NumPy frames."""
        if audit_exchange:
            if obs and "frames" in obs:
                raise ValueError("Audited frames must be passed with frames=")
            request_hash = _request_digest(obs or {}, frames or {})
        shm_meta: dict[str, dict[str, Any]] = {}
        if frames:
            for key, arr in frames.items():
                if hasattr(arr, "tobytes") and hasattr(arr, "shape") and hasattr(arr, "dtype"):
                    raw_view = memoryview(arr).cast("B")
                    nbytes = len(raw_view)
                    shape = [int(d) for d in arr.shape]
                    dtype = str(arr.dtype)
                elif isinstance(arr, (bytes, bytearray, memoryview)):
                    raw_view = memoryview(arr).cast("B")
                    nbytes = len(raw_view)
                    shape = [nbytes]
                    dtype = "uint8"
                else:
                    raise TypeError(f"Unsupported frame type for {key!r}: {type(arr)!r}")
                shm = self._ensure_shm(key, nbytes)
                shm.buf[:nbytes] = raw_view
                shm_meta[key] = {
                    "name": shm.name,
                    "shape": shape,
                    "dtype": dtype,
                    "nbytes": nbytes,
                }
        packet = {"op": "act", "obs": dict(obs or {}), "shm_frames": shm_meta}
        if audit_exchange:
            packet["audit_exchange"] = True
        if sim_turn is not None:
            packet["sim_turn"] = sim_turn
        if expected_checkpoint is not None:
            packet["expected_checkpoint"] = str(expected_checkpoint)
        _send_msg(self._sock, packet)
        resp = _recv_msg(self._sock)
        if not resp.get("ok"):
            raise RuntimeError(f"MicroBatchPolicyServer error: {resp.get('error')}")
        if audit_exchange and resp.get("exchange") != {
            "inputs": request_hash, "chunks": _json_digest(resp["action"]).hex()
        }:
            raise RuntimeError("Policy request or response changed in transit")
        return resp

    def end_episode(self) -> None:
        """Tell a cycle-aware server to stop expecting this episode's next request."""
        _send_msg(self._sock, {"op": "episode_end"})
        if not _recv_msg(self._sock).get("ok"):
            raise RuntimeError("Policy server did not acknowledge episode completion")

    def reload_checkpoint(self, checkpoint_path: str | Path) -> dict[str, Any]:
        _send_msg(self._sock, {"op": "reload", "checkpoint": str(checkpoint_path)})
        resp = _recv_msg(self._sock)
        if not resp.get("ok"):
            raise RuntimeError(f"Checkpoint reload failed: {resp.get('error')}")
        return resp

    def stats(self) -> dict[str, Any]:
        _send_msg(self._sock, {"op": "stats"})
        return _recv_msg(self._sock).get("stats", {})

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._sock.close()
        except Exception:
            pass
        for shm, _ in self._shms.values():
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass
        self._shms.clear()

    def __enter__(self) -> "MicroBatchPolicyClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def serve_policy(
    act_batch_fn: Callable[[list[dict[str, Any]]], list[Any]],
    *,
    socket_path: str | Path,
    max_batch_size: int = 12,
    max_wait_ms: float = 3.0,
    reload_fn: Callable[[str], None] | None = None,
    canonical_batch: bool = False,
    adaptive_wait: bool = False,
    bucket_key_fn: Callable[[dict[str, Any]], Any] | None = None,
    initial_checkpoint: str | None = None,
    blocking: bool = False,
) -> MicroBatchPolicyServer:
    """Two-line helper to expose any batched VLA policy over local zero-copy SHM IPC."""
    server = MicroBatchPolicyServer(
        act_batch_fn,
        socket_path=socket_path,
        max_batch_size=max_batch_size,
        max_wait_ms=max_wait_ms,
        reload_fn=reload_fn,
        canonical_batch=canonical_batch,
        adaptive_wait=adaptive_wait,
        bucket_key_fn=bucket_key_fn,
        initial_checkpoint=initial_checkpoint,
    )
    server.start()
    if blocking:
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
    return server
