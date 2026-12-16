"""Time and invocation count for a synchronous server with returning clients.

All nonempty batches cost one service interval. Chains are ready at time
zero, with a common return delay. See docs/call_frontier.md for the model,
the proof of completeness and the CPU work relaxation.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate, chain, repeat
from typing import Iterable, Iterator

from .return_schedule import _dimensions


def _ceil(total, width):
    return (total + width - 1) // width


@dataclass(frozen=True)
class Plan:
    """A nondominated plan. Service and gap share the same integer time unit."""

    demand: tuple[int, ...]
    width: int
    service: int
    gap: int
    calls: int
    ticks: int
    rounds: int
    terminal: int

    def batches(self) -> Iterator[tuple[int, tuple[int, ...]]]:
        """Yield starts and chain indices, using O(number of chains) storage."""
        if not self.calls:
            return
        base, extra = divmod(self.calls - self.terminal, self.rounds or 1)
        groups = chain(repeat(base + 1, extra), repeat(base, self.rounds - extra), [self.terminal])
        remaining = {i: size for i, size in enumerate(self.demand)}
        start = 0
        for count in groups:
            jobs = sorted(remaining, key=lambda i: (-remaining[i], i))[:count*self.width]
            for j in range(0, len(jobs), self.width):
                selected = tuple(jobs[j:j+self.width])
                yield start + j//self.width*self.service, selected
                for i in selected:
                    remaining[i] -= 1
                    if not remaining[i]:
                        del remaining[i]
            start += max(self.service + self.gap, count*self.service)


@dataclass(frozen=True)
class Budget:
    """Global CPU-work relaxation. Does not promise per-instant feasibility."""

    plan: Plan
    lane_ticks: int
    cpu_ticks: int

    @property
    def ticks(self):
        return max(self.lane_ticks, self.cpu_ticks)


def work_budget(plans: Iterable[Plan], *, cores: int, fixed_cpu: int, call_cpu: int,
                outside: int = 0) -> Budget:
    """Minimize max(lane elapsed, CPU work / cores), then prefer fewer calls.

    Supply one complete frontier. The CPU terms are nonnegative integer
    core-ticks for all other work and each call. The outside term is a
    fixed elapsed time on the lane, e.g. input fill and output drain.
    """
    if (type(cores) is not int or cores < 1 or
            any(type(x) is not int or x < 0 for x in (fixed_cpu, call_cpu, outside))):
        raise ValueError("Use positive integer cores and nonnegative integer costs")
    best = reference = None
    for p in plans:
        key = (p.demand, p.width, p.service, p.gap)
        if reference is not None and key != reference:
            raise ValueError("Mixed timing scenarios")
        reference = key
        option = Budget(p, p.ticks + outside, _ceil(fixed_cpu + call_cpu*p.calls, cores))
        if best is None or (option.ticks, p.calls) < (best.ticks, best.plan.calls):
            best = option
    if best is None:
        raise ValueError("Use a nonempty frontier")
    return best


def _minimum(prefix, width, rounds):
    """Fewest calls in the given number of interchangeable nonterminal rounds."""
    volume = prefix[-1]
    base = volume // (rounds*width)
    full = rounds*base*width
    extra = _ceil(volume - full, width)
    # Only ranks strictly between the two row capacities have mixed slopes.
    offset = base*width
    for k in range(offset+1, min(len(prefix), offset+width)):
        extra = max(extra, _ceil(prefix[k]-full, k-offset))
    return base*rounds + extra


def call_frontier(queries: Iterable[int], width: int, service: int, gap: int) -> tuple[Plan, ...]:
    """All nondominated (calls, elapsed ticks) in order of increasing calls.

    Durations need not divide one another. This is a finite-demand planner
    for known chains. Never use an estimate here to truncate a live episode.
    """
    separation, m = _dimensions(width, service, gap)
    demand = tuple(queries)
    if any(type(q) is not int or q < 1 for q in demand):
        raise ValueError("Expected positive integer chain lengths")
    if not demand:
        return (Plan((), width, service, gap, 0, 0, 0, 0),)
    longest = min(_ceil(separation, service), _ceil(len(demand), width))
    premium = (m+1)*service - separation
    jobs = sorted(demand, reverse=True)
    best = {}
    for terminal in range(1, longest+1):
        # By exchange we may assign the terminal row to the largest
        # chains first. Constructing the witness works in forward order.
        split = terminal*width
        rest = [v-1 for v in jobs[:split]] + jobs[split:]
        prefix = tuple(accumulate(sorted(rest, reverse=True), initial=0))
        volume = prefix[-1]
        smallest = max(prefix[1], _ceil(volume, width))
        rounds = max(prefix[1], _ceil(volume, longest*width))
        while True:
            active = _minimum(prefix, width, rounds) if rounds else 0
            calls = active + terminal
            ticks = rounds*separation + max(0, active - m*rounds)*premium + terminal*service
            if calls not in best or ticks < best[calls].ticks:
                best[calls] = Plan(demand, width, service, gap, calls, ticks, rounds, terminal)
            # For fixed call count the cost no longer decreases as rounds
            # grow. The smallest count is always feasible by 'smallest'.
            if active == smallest:
                break
            rounds += 1

    out = []
    for n in sorted(best):
        if not out or best[n].ticks < out[-1].ticks:
            out.append(best[n])
    return tuple(out)
