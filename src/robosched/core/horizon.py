"""Online duration ordering for finite, closed-loop evaluation sweeps.

A long episode launched late cannot exploit the remaining parallelism, even
on a server with spare batch capacity. Balance the cost of delaying a long
chain against the measured cost of opening another simulation. Forecasts
change only dispatch priority, never the set of required records.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import ceil, floor, sqrt
from statistics import median

from .adaptive import Controller
from .family_dispatch import project_families
from .occupancy import Occupancy
from .window import make_window


def cached(queue, slot, key):
    if queue.resident.get(slot) == key:
        return True
    return key[1:] in queue.sim_cache.get(slot, ())


def projected_units(estimator, key, live):
    """Include unfinished runs in duration prediction without labeling them.

    Use the existing shrunk cost estimate. Only increase the prediction if
    surviving runs indicate longer chains. Shrink this correction as actual
    completions accumulate. The correction is a heuristic, not a confidence
    bound or an observation for a statistical test.
    """
    ck, _, group = key
    base = estimator.task_cost_units(group, ck)
    samples = estimator.ckpt_task_units.get((ck, group), ())
    weight = len(samples) + estimator.shrinkage_strength
    correction = sum(max(0.0, u - base) for u in live) / max(1.0, weight + len(live))
    return max(1.0, estimator.task_priority_score(group, ck) + correction)


def bounded_units(estimator, key, live, limit):
    """A weak finite-horizon prior for an unseen group, never a label."""
    units = projected_units(estimator, key, live)
    if not limit:
        return units
    h = int(limit)
    if key[2] not in estimator.prior_task_units and not estimator.task_unit_samples.get(key[2]):
        # With no group observations, a discrete uniform duration on 1..H
        # avoids treating an unseen 520-step task as a typical short success.
        cold = (h + 1) / 2 + estimator.risk_beta * sqrt((h * h - 1) / 12)
        correction = sum(max(0, u - cold) for u in live) / max(1, len(live) + estimator.shrinkage_strength)
        units = cold + correction
    return max(1.0, min(h, units))


def warm_capacity(deadline, duration, releases):
    """Slots on local owners for additional equal-duration items by deadline."""
    return sum(max(0, floor((deadline - r) / duration + 1e-9)) for r in releases)


class HorizonController(Controller):
    """Charge whole service calls, previous setup and replica contention in seconds."""

    def __init__(self, *, capacity=False, occupancy=False, openings=False, priced=False, family=False):
        super().__init__(joint=True)
        self.capacity = capacity or occupancy or openings or priced or family
        self.priced = priced or family
        self.family = family
        self.openings = openings
        self.populations = defaultdict(Occupancy) if occupancy else None

    def forget(self, node_id):
        super().forget(node_id)
        if self.populations is not None:
            self.populations.pop(node_id, None)

    def observe(self, node, result, lease, routes):
        super().observe(node, result, lease, routes)
        if self.populations is not None and node.replicas == 1:
            self.populations[node.node_id].observe(result.get("metadata"), node.active_checkpoint)

    def dispatch(self, queue, node, estimator, now, idle, groups, want, bind, emit):
        nid, lanes = node.node_id, max(1, node.replicas)
        history = self.history[nid]
        curve = self.batches[nid].curve()
        reset = median(history.resets or [0.0])
        build = median(history.switches or history.initial or [estimator.effective_switch_overhead_s()])
        pressure = median(history.contention or [0.0])
        solo = median(history.solo) if history.solo else 1 / estimator.predict_worker_rate(node, 1)
        active = Counter(queue.key(iid) for iid in queue.routes)
        local = {slot: iid for iid, slot in queue.routes.items() if slot[0] == nid}
        busy = Counter(w % lanes for _, w in local)
        admission = {}
        if self.populations is not None and lanes == 1 and groups:
            checkpoint = next(iter(groups))[0]
            admission = self.populations[nid].target(
                checkpoint, len(local) + len(idle), sum(len(queue.pending[k]) for k in groups)
            )
            want = min(want, max(0, admission["admit"] - len(local)))
            if not want:
                return
        # Only lanes and slots actually offered in this pull may be assigned.
        if admission:
            # When admitting a subset, prioritize warm compatible contexts
            # over stale cache entries and over opening an extra process.
            eligible = sorted(idle, key=lambda s: (
                queue.resident.get(s) not in groups, not queue.sim_cache.get(s), s[1]
            ))[:want]
        else:
            eligible = sorted(idle, key=lambda s: (not queue.sim_cache.get(s), busy[s[1] % lanes], s[1]))[:want]
        population = busy + Counter(w % lanes for _, w in eligible)

        def cost(units, lane):
            n = max(1, population[lane])
            if curve:
                calls = ceil(units / curve.stride)
                return calls * (curve.service + curve.gap) * curve.factor(n)
            return units * solo * (1.0 + pressure * (n - 1))

        # Each worker's current chain constrains the tail. Its next lease
        # may find that group already warm, even on a different checkpoint.
        live = defaultdict(list)
        release = defaultdict(list)
        grid = (self.openings or self.family) and lanes == 1 and curve is not None
        owners = defaultdict(list)
        load = Counter()
        for (host, w), iid in local.items():
            lane = w % lanes
            key, item = queue.key(iid), queue.items[iid]
            step, horizon = node.inflight_progress.get(iid, (0, None))
            count = item.get("expected_results", 1)
            if step > 0 and count == 1:
                residual = estimator.expected_remaining_units(
                    key[2], step, max_steps=horizon or item.get("max_steps"), checkpoint_id=key[0]
                )
                live[key].append(step + residual)
                eta = cost(residual, lane)
            else:
                age = max(0.0, now - node.leased_items.get(iid, now))
                estimate = (bounded_units(estimator, key, (), item.get("max_steps")) if self.capacity
                            else estimator.task_cost_units(key[2], key[0]))
                service = count * (reset + cost(estimate, lane))
                eta = max(0.1 * service, (build if iid in self.cold else 0.0) + service - age)
            release[key].append(eta)
            load[lane] += eta
            if grid:
                # Back out the number of outstanding calls at the measured
                # service rate. Count a live lease at least once, even if
                # the model thinks it should already have finished.
                if count != 1 or curve.service < 1e-6:
                    grid = False
                else:
                    owners[key].append(max(1, ceil(eta / cost(curve.stride, lane))))

        if self.capacity:
            heads = {k: queue.items[queue.pending[k][0]] for k in groups}
            units = {k: bounded_units(estimator, k, live[k], heads[k].get("max_steps")) for k in groups}
        else:
            units = {k: projected_units(estimator, k, live[k]) for k in groups}
        # Assign flexible workers last. For replicas, fill the shorter queue
        # first so that a long cold-start chain does not stack on one lane.
        choices = {s: {k for k in groups if cached(queue, s, k)} for s in eligible}

        def ordered(k):
            return queue.items[queue.pending[k][0]]["ordinal"], queue.pending[k][0]

        target = 0.0
        window = None
        if self.capacity and eligible:
            # A fluid completion target, measured in local worker-seconds.
            # A build is unavoidable only when there is no resident owner.
            # The batch curve prices contention inside each worker's cycle.
            warm = set().union(*choices.values())
            work = sum(load.values())
            target = max((t for times in release.values() for t in times), default=0.0)
            lane = min(population, key=population.get)
            for k in sorted(groups):
                seconds = heads[k].get("expected_results", 1) * (reset + cost(units[k], lane))
                setup = 0.0 if k in warm or release.get(k) else build
                work += len(queue.pending[k]) * seconds + setup
                target = max(target, seconds + setup)
            target = max(target, work / max(1, sum(population.values())))
            if grid and self.family:
                solution = project_families(
                    curve, groups, owners, choices, heads, lambda k: len(queue.pending[k]),
                    units, reset, build,
                )
                if solution is not None:
                    launches, certificate = solution
                    if not launches:
                        # Unlike the adaptive rule, this is a joint decision
                        # across the offered slots. Coalesce unchanged polls.
                        signature = (tuple(sorted(local.items())), tuple(eligible), certificate)
                        if emit is not None and self.last_wait.get(nid) != signature:
                            emit(dict(worker_id=eligible[0][1], choice="wait", group_id=None,
                                      batch_curve=curve.trace(), family_plan=certificate,
                                      family_size=0, family_ticks=certificate["ticks"]))
                        self.last_wait[nid] = signature
                        return
                    self.last_wait.pop(nid, None)
                    for i, (slot, key, hit) in enumerate(launches):
                        reason = "hit" if hit else ("split" if active[key] else "cold")
                        duration = reset + cost(units[key], 0)
                        setup = 0.0 if hit else build
                        if emit is not None:
                            emit(dict(worker_id=slot[1], choice=reason, group_id=key[2],
                                      predicted_s=duration+setup, priority_s=duration-setup,
                                      build_s=setup, projected_units=units[key], lane=0,
                                      active=active[key], lane_work_s=load[0], batch_curve=curve.trace(),
                                      family_ticks=certificate["ticks"], family_size=len(launches),
                                      **({"family_plan": certificate} if i == 0 else {})))
                        load[0] += duration + setup
                        active[key] += 1
                        bind(slot, key, reason)
                    return
            if grid and self.openings:
                window = make_window(
                    curve, sum(population.values()), reset, build, groups, owners,
                    lambda k: len(queue.pending[k]), (h.get("expected_results", 1) for h in heads.values()),
                    units, warm,
                )
                if window:
                    target = window.ticks * window.tick
        self.last_wait.pop(nid, None)
        while eligible and groups:
            slot = min(eligible, key=lambda s: (
                len(choices[s] & groups) or len(groups) + 1, load[s[1] % lanes], s[1]
            ))
            eligible.remove(slot)
            lane = slot[1] % lanes
            options = []
            warm_s = (max((reset + cost(units[k], lane) for k in choices[slot] & groups), default=0.0)
                      if window else 0.0)
            for key in groups:
                hit = key in choices[slot]
                count = len(queue.pending[key])
                if not hit and count <= sum(key in choices[s] for s in eligible):
                    continue
                iid = queue.pending[key][0]
                copies = queue.items[iid].get("expected_results", 1)
                duration = copies * (reset + cost(units[key], lane))
                setup = 0.0 if hit else build
                # For a nearly drained group, do not pay more to open a
                # duplicate than to let the already-running owners finish.
                if not hit and len(release[key]) >= count and sorted(release[key])[count - 1] < setup:
                    continue
                score = duration - setup
                # If owners already have enough slots, prefer serving other
                # groups before creating another copy. A true cache hit costs
                # no new setup. Do not idle just because of this forecast.
                decision = None
                if window:
                    decision = window.decision(key, setup + reset, warm_s, hit)
                    tier, limit, _, _ = decision
                    spare = limit.capacity
                else:
                    spare = warm_capacity(target, duration, release[key]) if self.capacity else 0
                    tier = int(not hit and spare >= count)
                # A spare future slot alone should not indefinitely postpone
                # the longest chain. Compare the cost in seconds first, then
                # favor a needed opening over a redundant copy at equal cost.
                rank = ((0, -score, tier) if self.priced else (tier, -score)) + (
                    not hit, active[key], -count, *ordered(key)
                )
                options.append((rank, key, duration, setup, hit, spare, decision))
            if not options:
                continue
            rank, key, duration, setup, hit, spare, decision = min(options)
            reason = "hit" if hit else ("split" if active[key] else "cold")
            if emit is not None:
                emit(dict(worker_id=slot[1], choice=reason, group_id=key[2], predicted_s=duration + setup,
                          priority_s=-rank[1], build_s=setup, projected_units=units[key],
                          **(dict(target_s=target, owner_slots=spare, pending=len(queue.pending[key]))
                             if self.capacity else {}),
                          active=active[key], lane=lane, lane_work_s=load[lane],
                          batch_curve=curve.trace() if curve else None,
                          **(dict(opening=window.trace(key, decision)) if window else {}), **admission))
            if window:
                window.assign(key)
            active[key] += 1
            load[lane] += duration + setup
            release[key].append(duration + setup)
            bind(slot, key, reason)
