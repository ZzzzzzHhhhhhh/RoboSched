"""Opt-in, bounded host timings for a single CLI process. No request payloads."""

from __future__ import annotations

import json
import math
import random
import sys
import threading
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

_PREFIX = "ROBOSCHED_PROFILE "
_current = None
_LIMIT = 2048


class Profile:
    """Exact totals and a uniform reservoir for percentiles, isolated from policy RNG."""

    def __init__(self):
        self.started = time.perf_counter()
        self.cpu = time.process_time()
        self.lock = threading.Lock()
        self.rng = random.Random(1821)
        self.stages = {}
        self.counters = {}

    def record(self, name, seconds):
        with self.lock:
            if name not in self.stages:
                self.stages[name] = [0, 0.0, 0.0, []]
            s = self.stages[name]
            s[0] += 1
            s[1] += seconds
            s[2] = max(s[2], seconds)
            if len(s[3]) < _LIMIT:
                s[3].append(seconds)
            else:
                pos = self.rng.randrange(s[0])
                if pos < _LIMIT:
                    s[3][pos] = seconds

    def count(self, name, n):
        with self.lock:
            self.counters[name] = self.counters.get(name, 0) + n

    def summary(self):
        with self.lock:
            rows = {}
            for key, (n, total, maximum, samples) in self.stages.items():
                v = sorted(samples)
                rows[key] = {
                    "calls": n,
                    "total_s": round(total, 7),
                    "mean_ms": round(total * 1000 / n, 6),
                    "p50_ms": round(v[math.ceil(0.50 * len(v)) - 1] * 1000, 6),
                    "p95_ms": round(v[math.ceil(0.95 * len(v)) - 1] * 1000, 6),
                    "max_ms": round(maximum * 1000, 6),
                }
            memory = None
            if sys.platform == "darwin" or sys.platform.startswith("linux"):
                import resource

                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                memory = peak if sys.platform == "darwin" else peak * 1024
            return {
                "wall_s": round(time.perf_counter() - self.started, 6),
                "peak_rss_bytes": memory,
                "cpu_s": round(time.process_time() - self.cpu, 6),
                "stages": rows,
                "counters": dict(self.counters),
            }


@contextmanager
def process(enabled):
    """One process per coordinator/agent. Leave imports and global RNG untouched."""
    global _current
    if not enabled:
        yield
        return
    prev = _current
    profile = _current = Profile()
    try:
        yield
    finally:
        _current = prev
        print(
            _PREFIX + json.dumps(profile.summary(), separators=(",", ":")), flush=True
        )


def record(name, seconds):
    if _current is not None:
        _current.record(name, seconds)


def count(name, n=1):
    if _current is not None:
        _current.count(name, n)


def call(name, func, *args, **kwargs):
    active = _current
    if active is None:
        return func(*args, **kwargs)
    start = time.perf_counter()
    try:
        return func(*args, **kwargs)
    finally:
        active.record(name, time.perf_counter() - start)


def bind(name, func):
    """Resolve the disabled path once, outside per-step loops."""
    if _current is None:
        return func

    @wraps(func)
    def measured(*args, **kwargs):
        return call(name, func, *args, **kwargs)

    return measured


def _read(path):
    if not path.is_file():
        return None
    result = None
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(_PREFIX):
                try:
                    data = json.loads(line[len(_PREFIX) :])
                    if isinstance(data, dict) and "stages" in data:
                        result = data
                except ValueError:
                    continue
    return result


def collect(directory: Path, names, started, ready):
    report = {
        "schema": 1,
        "launcher_s": round(time.perf_counter() - started, 6),
        "coordinator_ready_s": round(ready - started, 6),
        "coordinator": _read(directory / "coordinator.log"),
        "nodes": {n: _read(directory / f"{n}.log") for n in names},
    }
    path = directory / "profile.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tmp.replace(path)
