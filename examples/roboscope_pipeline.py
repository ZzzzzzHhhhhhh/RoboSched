"""Opt-in RoboScope Kit service for the two native LIBERO policy templates.

Run this file with the policy interpreter. No changes to the Kit installation.
Use --wait-ms 0 to profile immediate batching. Only fast-mode act requests
enter the collection queue. The Kit still validates and routes every request.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
import uuid
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from queue import Queue
from typing import Any, TextIO


def quantile(values, q):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)] if ordered else 0.0


class ReturnWindow:
    """Track elapsed seconds from a policy reply to the next request of that episode."""

    def __init__(self, cap_s: float, mode: str):
        if not math.isfinite(cap_s) or cap_s < 0 or mode not in {"fixed", "adaptive"}:
            raise ValueError("Use a finite nonnegative wait and fixed or adaptive mode")
        self.cap_s = cap_s
        self.mode = mode
        self.outstanding: dict[str, float] = {}
        self.history: deque[float] = deque(maxlen=128)
        self.p50 = 0.0
        self.p95 = 0.0

    def arrived(self, episode: str, now: float) -> float | None:
        previous = self.outstanding.pop(episode, None)
        if previous is None:
            return None
        elapsed = max(0.0, now - previous)
        self.history.append(elapsed)
        self.p50 = quantile(self.history, 0.5)
        self.p95 = quantile(self.history, 0.95)
        return elapsed

    def replied(self, episodes, now: float):
        for episode in episodes:
            self.outstanding[episode] = now

    def ended(self, episode: str):
        self.outstanding.pop(episode, None)

    def until(self, opened: float, now: float) -> float:
        """Absolute deadline. Never extend the time cap after another arrival."""
        limit = opened + self.cap_s
        if self.mode == "fixed" or not self.history or now >= limit:
            return limit
        # If even a typical response is beyond our budget, launch immediately.
        # A short allowance accounts for observation serialization and jitter.
        slack = max(0.001, 0.1 * self.p95)
        return min(
            limit,
            max(
                (
                    sent + self.p95 + slack
                    for sent in self.outstanding.values()
                    if sent + self.p50 <= limit
                ),
                default=now,
            ),
        )


class CollectionQueue(Queue):
    """Gate only the first blocking take. Upstream drains the rest without waiting."""

    def __init__(self, target: int, window: ReturnWindow):
        super().__init__()
        if target < 2:
            raise ValueError("The batch cap must be at least two")
        self.target = target
        self.window = window
        self.stopping = False
        self.wait_s = 0.0
        self.turns: list[float] = []

    def _put(self, item):
        # Queue invokes this method with its mutex held.
        if item is None:
            self.stopping = True
        else:
            payload = item[0].get("payload")
            obs = payload.get("observation") if isinstance(payload, dict) else None
            episode = obs.get("episode_id") if isinstance(obs, dict) else None
            if isinstance(episode, str):
                turn = self.window.arrived(episode, time.monotonic())
                if turn is not None:
                    self.turns.append(turn)
        super()._put(item)

    def get(self, block=True, timeout=None):
        first = super().get(block, timeout)
        if first is None or not block or timeout is not None or not self.window.cap_s:
            return first
        with self.not_empty:
            opened = time.monotonic()
            while self._qsize() < self.target - 1 and not self.stopping:
                now = time.monotonic()
                remaining = self.window.until(opened, now) - now
                if remaining <= 0:
                    break
                self.not_empty.wait(remaining)
            self.wait_s += time.monotonic() - opened
        return first

    def ended(self, episode):
        with self.not_empty:
            self.window.ended(episode)
            self.not_empty.notify_all()

    def begin(self):
        with self.mutex:
            state = self.wait_s, self.turns, self._qsize()
            self.wait_s, self.turns = 0.0, []
            return state


class MeasuredPolicy:
    """Time wall-clock policy calls including preprocessing and host output."""

    def __init__(
        self, policy, queue: CollectionQueue, trace: TextIO | None, capture=None
    ):
        self.inner = policy
        self.capture = capture
        self.queue = queue
        self.trace = trace
        self.last_end = None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def load(self, context):
        capabilities = self.inner.load(context)
        if capabilities.max_batch_size != self.queue.target:
            raise ValueError("Batch cap must match the policy capabilities")
        return capabilities

    def end_episode(self, episode_id):
        self.queue.ended(episode_id)
        return self.inner.end_episode(episode_id)

    def act(self, observation):
        # Strict mode uses the original single-observation call.
        return self._time((observation,), self.inner.act, observation, False)

    def act_batch(self, observations):
        return self._time(observations, self.inner.act_batch, observations, True)

    def _time(self, observations, call, arg, batched):
        if self.capture is not None:
            self.capture.record(observations)
        wait, turns, depth = self.queue.begin()
        start = time.monotonic()
        actions = call(arg)
        end = time.monotonic()
        if batched:
            with self.queue.mutex:
                self.queue.window.replied((o.episode_id for o in observations), end)
        if self.trace is not None:
            row = {
                "start_s": start,
                "b": len(observations),
                "cap": self.queue.target,
                "policy_ms": (end - start) * 1000,
                "gap_ms": (start - self.last_end) * 1000
                if self.last_end is not None
                else None,
                "gate_ms": wait * 1000,
                "backlog": depth,
                "returns_ms": [t * 1000 for t in turns],
            }
            self.trace.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.last_end = end
        return actions


def make_server(
    policy,
    socket_path,
    batch_size,
    wait_ms=0.0,
    mode="adaptive",
    trace=None,
    *,
    capture=None,
):
    from roboscope_kit import PolicyServer

    queue = CollectionQueue(batch_size, ReturnWindow(wait_ms / 1000.0, mode))
    server = PolicyServer(MeasuredPolicy(policy, queue, trace, capture), socket_path)
    # Kit 0.13 has no public queue factory. Fail before starting a thread on
    # incompatible versions. Preserve its duplicate handling and shutdown path.
    loop = getattr(getattr(server, "_batch_actions", None), "__code__", None)
    if (
        type(getattr(server, "_batch_queue", None)) is not Queue
        or loop is None
        or not {"_batch_queue", "get", "get_nowait"}.issubset(loop.co_names)
    ):
        raise RuntimeError(
            "Unexpected RoboScope batching API. Tested with roboscope-kit==0.13.0"
        )
    server._batch_queue = queue
    return server


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("No calls found")
    total = sum(r["policy_ms"] for r in rows)
    span = total + sum(r["gap_ms"] or 0 for r in rows[1:])
    turns = [x for r in rows for x in r["returns_ms"]]
    hist = {}
    for r in rows:
        hist.setdefault(r["b"], []).append(r["policy_ms"])
    return {
        "calls": len(rows),
        "requests": sum(r["b"] for r in rows),
        "mean_b": statistics.mean(r["b"] for r in rows),
        "full_batch_fraction": statistics.mean(r["b"] == r["cap"] for r in rows),
        "policy_wall_fraction": total / span if span else None,
        "collection_fraction": sum(r["gate_ms"] for r in rows[1:]) / span
        if span
        else None,
        "request_s": 1000 * sum(r["b"] for r in rows) / span if span else None,
        "return_p50_ms": quantile(turns, 0.50) if turns else None,
        "return_p95_ms": quantile(turns, 0.95) if turns else None,
        "batch_stats": {
            str(b): {
                "calls": len(v),
                "median_ms": statistics.median(v),
                "p95_ms": quantile(v, 0.95),
            }
            for b, v in sorted(hist.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("summary")
    show.add_argument("files", type=Path, nargs="+")
    show.add_argument("--skip", type=int, default=0, help="Skip warmup calls per file")
    serve = sub.add_parser("serve")
    serve.add_argument("--model", choices=("pi05", "groot"), required=True)
    serve.add_argument("--batch-size", type=int, default=8)
    serve.add_argument(
        "--wait-ms", type=float, default=0.0, help="Hard collection budget per batch"
    )
    serve.add_argument("--mode", choices=("fixed", "adaptive"), default="adaptive")
    serve.add_argument("--trace-dir", type=Path)
    serve.add_argument(
        "--capture-inputs",
        type=Path,
        help="Diagnostic only. Saves camera frames, state and text locally for up to one batch per process",
    )
    serve.add_argument(
        "--pi05-compile",
        action="store_true",
        help="Compile and check full batches during load",
    )
    args = parser.parse_args()
    if args.command == "summary":
        if args.skip < 0:
            parser.error("skip must be nonnegative")
        for path in args.files:
            with path.open() as f:
                rows = [json.loads(line) for line in f]
            print(
                json.dumps(
                    {"path": str(path), **summarize(rows[args.skip :])}, indent=2
                )
            )
        return

    if args.model == "pi05":
        from pi05_libero_batched_policy import Pi05BatchedLiberoPolicy

        policy = Pi05BatchedLiberoPolicy(
            max_batch_size=args.batch_size, compile_full_batch=args.pi05_compile
        )
    else:
        if args.pi05_compile:
            parser.error("--pi05-compile requires --model pi05")
        from groot_libero_batched_policy import GrootN17LiberoBatchedPolicy

        policy = GrootN17LiberoBatchedPolicy(max_batch_size=args.batch_size)

    capture = None
    if args.capture_inputs:
        from roboscope_batch_probe import Capture

        capture = Capture(args.capture_inputs, args.batch_size)
    log = nullcontext(None)
    if args.trace_dir:
        args.trace_dir.mkdir(parents=True, exist_ok=True)
        log = (args.trace_dir / f"batches-{os.getpid()}-{uuid.uuid4().hex}.jsonl").open(
            "x", buffering=1
        )
    with log as trace:
        make_server(
            policy,
            os.environ["ROBOSCOPE_INFERENCE_SOCKET"],
            args.batch_size,
            args.wait_ms,
            args.mode,
            trace,
            capture=capture,
        ).serve()


if __name__ == "__main__":
    main()
