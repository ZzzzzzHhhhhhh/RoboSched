"""Optional two-way overlap for independent vector slots and a pure policy.

Only one environment call may be in flight. Drain it before any reset, refill,
checkpoint change or result publication. No action from a future state is ever
applied ahead of its slot. An unused policy prediction may be discarded.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from robosched import profiling


def check_step(out, n):
    for column in (out.observations, out.dones, out.successes, out.steps_delta):
        if column is None or len(column) != n:
            raise ValueError("step output does not match active slots")
    for column in (out.infos, out.progresses):
        if column is not None and len(column) != n:
            raise ValueError("step output does not match active slots")
    return out


def _merge(x, y, m, n):
    if x is None and y is None:
        return None
    return (list(x) if x is not None else [None] * m) + (
        list(y) if y is not None else [None] * n
    )


class SplitStep:
    """Single owner of the asynchronous simulation executor for one drain."""

    def __init__(self, act, step, output_type, threshold):
        self.act = act
        self.step = step
        self.make_output = output_type
        self.threshold = threshold
        self.pending = None
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="robosched-step")

    def invalidate(self):
        self.pending = None

    def close(self):
        self.invalidate()
        self.pool.shutdown(wait=True)

    def _predict(self, obs, items):
        values = self.act(obs, items)
        if len(values) != len(items):
            raise ValueError("action count does not match active slots")
        return values

    def advance(self, ids, observations, items):
        n = len(ids)
        cached = self.pending
        self.pending = None
        if n < self.threshold:
            return check_step(self.step(ids, self._predict(observations, items)), n)
        m = n // 2
        first = ids[:m]
        other = ids[m:]
        # The runner invalidates on every cancellation, assignment and reset.
        if cached is not None and cached[0] == first:
            a = cached[1]
            profiling.count("prefetch_used")
        else:
            a = self._predict(observations[:m], items[:m])
        future = self.pool.submit(self.step, first, a)
        b = self._predict(observations[m:], items[m:])
        left = check_step(profiling.call("vector.wait_step", future.result), m)
        future = self.pool.submit(self.step, other, b)
        if not any(left.dones):
            # This may be discarded on a last-slot termination or membership change.
            self.pending = (first, self._predict(list(left.observations), items[:m]))
        right = check_step(profiling.call("vector.wait_step", future.result), n - m)
        return self.make_output(
            list(left.observations) + list(right.observations),
            list(left.dones) + list(right.dones),
            list(left.successes) + list(right.successes),
            list(left.steps_delta) + list(right.steps_delta),
            progresses=_merge(left.progresses, right.progresses, m, n - m),
            infos=_merge(left.infos, right.infos, m, n - m),
        )
