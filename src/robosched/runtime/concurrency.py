"""Opt-in, bounded probe for oversubscribed RoboScope pools. No extra episodes."""

from __future__ import annotations


class RefillWindow:
    """Throttle empty probes only while local work can advance. Never sleep a live slot."""

    def __init__(self):
        self.next_try = 0.0
        self.interval = 0.0
        self.last_active = 0

    def due(self, active: int, now: float) -> bool:
        return not active or active != self.last_active or now >= self.next_try

    def observe(self, active: int, action: str, now: float) -> None:
        self.last_active = active
        if action == "wait" and active:
            self.interval = min(0.080, max(0.020, self.interval * 2))
            self.next_try = now + self.interval
        else:
            self.next_try = self.interval = 0.0


class ConcurrencyProbe:
    """Compare a smaller live lease cap with the original cap in alternating windows.

    Keep all worker processes warm. Ignore transition completions. Require two
    wins over all three reference windows. A GPU throttle invalidates the probe.
    This is a throughput heuristic, not a test of outcome equivalence.
    """

    def __init__(self, ceiling: int):
        if ceiling < 2:
            raise ValueError("need at least two workers")
        self.ceiling = ceiling
        smaller = max(1, 3 * ceiling // 4)
        self.plan = [ceiling, smaller, ceiling, smaller, ceiling]
        self.target = ceiling
        self.history: list[dict] = []
        self.finished = False
        self.reason = "probing"
        self._reset_window()

    def _reset_window(self) -> None:
        self._settle = self.ceiling
        self._count = 0
        self._steps = 0
        self._start = None

    def _finish(self, target: int, reason: str) -> int:
        self.target = target
        self.reason = reason
        self.finished = True
        return target

    def observe(self, *, steps: int, now: float, remaining: int, ceiling: int) -> int:
        if ceiling < self.ceiling:
            self._finish(self.ceiling, "external_limit")
            return max(0, ceiling)
        if self.finished:
            return self.target
        if (
            remaining < self.ceiling * (3 * (len(self.plan) - len(self.history)) + 2)
            and self._settle == self.ceiling
        ):
            return self._finish(self.ceiling, "short_run")
        if self._settle:
            self._settle -= 1
            if not self._settle:
                self._start = now
            return self.target
        self._count += 1
        self._steps += int(steps)
        elapsed = now - self._start
        if self._count < 2 * self.ceiling or elapsed <= 0:
            return self.target
        self.history.append(
            dict(
                k=self.target,
                episodes=self._count,
                seconds=elapsed,
                steps=self._steps,
                rate=self._steps / elapsed,
            )
        )
        if len(self.history) < len(self.plan):
            self.target = self.plan[len(self.history)]
            self._reset_window()
            return self.target
        reference = max(x["rate"] for x in self.history[::2])
        trial = min(x["rate"] for x in self.history[1::2])
        if trial > 1.05 * reference and remaining > 2 * self.ceiling:
            return self._finish(self.plan[1], "repeated_gain")
        return self._finish(self.ceiling, "keep_reference")

    def report(self) -> dict:
        return dict(
            target=self.target, plan=self.plan, reason=self.reason, history=self.history
        )
