"""Project unleased episodes onto the joint family model. Issue only first jobs."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from math import ceil, isfinite

from .family_setup import Family, fastest_setups


@lru_cache(maxsize=8)
def _plan(groups, width, spacing, setup, budget):
    # During a drain, repeated polls may have identical discretized costs.
    # Never cache the mutable slot map, checkpoint identifiers or the leases.
    return fastest_setups(groups, width, spacing, setup=setup, budget=budget)


def project_families(curve, groups, active, choices, heads, count, demand, reset, build):
    """Return a plan for this local pull, or None when sharing is still required.

    Active owners cannot move. A worker with several warm layouts is given
    one provisional family. Only eligibility in this pull confers a right
    to assign an item. No model can lease a busy slot or reserve future jobs.
    """
    if (not curve or not groups or not choices or
            not all(isfinite(x) and 0 <= x <= 1e6 for x in (curve.service, curve.gap, build, reset))
            or curve.service < 1e-6 or not 0 < curve.capacity <= 10**6
            or not 0 < curve.stride <= 10**6
            or any(h.get("expected_results", 1) != 1 for h in heads.values())):
        return None
    keys = sorted(set(groups) | set(active))
    if sum(not active.get(k) for k in groups) > len(choices):
        return None
    warm = defaultdict(list)
    free = []
    for slot in sorted(choices, key=lambda s: (len(choices[s]), s)):
        available = [k for k in choices[slot] if len(warm[k]) < count(k)]
        if not available:
            free.append(slot)
            continue
        key = min(available, key=lambda k: (bool(active.get(k) or warm[k]), -demand[k], k))
        warm[key].append(slot)

    families = [
        Family(tuple(active.get(k, ())) + (0,)*len(warm[k]), count(k) if k in groups else 0,
               max(1, ceil(demand[k]/curve.stride)) if k in groups else 1)
        for k in keys
    ]
    if sum(not g.owners and g.jobs > 0 for g in families) > len(free):
        return None
    width = curve.capacity
    spacing = 1 + ceil(curve.gap / curve.service)
    setup = ceil((build + reset) / curve.service)
    plan = _plan(tuple(families), width, spacing, setup, len(free))
    if plan is None:
        return None

    launches = []
    for i, key in enumerate(keys):
        for slot, q in zip(warm[key], plan.resident[i][len(active.get(key, ())):]):
            if q:
                launches.append((slot, key, True))
        for _ in plan.opened[i]:
            launches.append((free.pop(), key, False))
    evidence = dict(width=width, spacing=spacing, setup=setup, budget=len(free)+plan.copies,
                    ticks=plan.ticks, counts=plan.counts,
                    families=[(k, g.owners, g.jobs, g.length) for k, g in zip(keys, families)])
    return launches, evidence
