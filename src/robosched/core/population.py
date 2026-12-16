"""Worker demand for repeated, fixed-width calls in a two-stage pipeline.

Independent lanes, a stage time independent of batch occupancy and a common
simulation gap. All times use the same integer tick. See docs/population.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .replica_schedule import replica_bounds
from .return_schedule import fastest_period


@dataclass(frozen=True)
class Population:
    workers: int
    saturation: int
    spacing: int
    separation: int
    lower: Fraction
    upper: Fraction
    bottleneck: str


def _balanced(count: int, replicas: int, width: int, spacing: int, gap: int) -> Fraction:
    """The runtime assigns client IDs modulo the number of replicas."""
    k, rem = divmod(count, replicas)
    result = Fraction()
    for workers, lanes in ((k, replicas-rem), (k+1, rem)):
        if workers and lanes:
            period = fastest_period(workers, width, spacing, gap)
            result += Fraction(lanes * period.requests, period.ticks)
    return result


def population(workers: int, replicas: int, width: int, prep: int, execute: int, gap: int, *,
               overlap: bool = False, routing: str = "fixed") -> Population:
    """Bracket optimal requests per tick on identical lanes with a fixed physical budget.

    Each lane has its own CPU and GPU stage. Overlap changes the spacing
    between calls. Every request still pays both stages before returning.
    A pooled bound is an ideal, independent of any particular live router.
    """
    if (any(type(x) is not int or x <= 0 for x in (workers, replicas, width, execute))
            or any(type(x) is not int or x < 0 for x in (prep, gap))
            or type(overlap) is not bool or routing not in ("fixed", "pooled")):
        raise ValueError("Invalid worker budget, routing or service ticks")
    spacing = max(prep, execute) if overlap else prep + execute
    separation = prep + execute + gap
    delay = separation - spacing
    bound = replica_bounds(workers, replicas, width, spacing, delay)
    if routing == "fixed":
        lower = upper = _balanced(workers, replicas, width, spacing, delay)
        saturation = bound.fixed_saturation
    else:
        lower, upper = bound.lower, bound.upper
        saturation = bound.saturation
    bottleneck = ("sim_workers" if workers < saturation else
                  "prep" if overlap and prep > execute else "service")
    return Population(workers, saturation, spacing, separation, lower, upper, bottleneck)


def size_pool(workers: int, replicas: int, width: int, prep: int, execute: int, gap: int, *,
              overlap: bool = False, routing: str = "fixed", target: Fraction = Fraction(1)) -> Population:
    """Smallest pool retaining at least target of the attainable rate under a worker cap.

    The rate used throughout is the constructive lower bound. It equals the
    optimum for fixed modulo routing and for at most two pooled replicas.
    """
    if not isinstance(target, Fraction) or not 0 < target <= 1:
        raise ValueError("Use a target fraction in (0, 1]")

    def plan(count):
        return population(count, replicas, width, prep, execute, gap, overlap=overlap, routing=routing)

    maximum = plan(workers)
    required = maximum.lower * target
    low, high = 1, min(workers, maximum.saturation)
    while low < high:
        middle = (low + high) // 2
        if plan(middle).lower >= required:
            high = middle
        else:
            low = middle + 1
    return plan(low)
