"""Online duration ordering for finite, closed-loop evaluation sweeps.

A long episode launched late cannot exploit the remaining parallelism, even
on a server with spare batch capacity. Balance the cost of delaying a long
chain against the measured cost of opening another simulation. Forecasts
change only dispatch priority, never the set of required records.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import ceil
from statistics import median

from .adaptive import Controller


def cached(queue, slot, key):
    if queue.resident.get(slot) == key:
        return True
    suite, groups = queue.sim_cache.get(slot, (None, ()))
    return key[1] == suite and key[2] in groups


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


class HorizonController(Controller):
    """Charge whole service calls, previous setup and replica contention in seconds."""

    def __init__(self):
        super().__init__(joint=True)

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
        # Only lanes and slots actually offered in this pull may be assigned.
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
                service = count * (reset + cost(estimator.task_cost_units(key[2], key[0]), lane))
                eta = max(0.1 * service, (build if iid in self.cold else 0.0) + service - age)
            release[key].append(eta)
            load[lane] += eta

        units = {k: projected_units(estimator, k, live[k]) for k in groups}
        # Assign flexible workers last. For replicas, fill the shorter queue
        # first so that a long cold-start chain does not stack on one lane.
        choices = {s: {k for k in groups if cached(queue, s, k)} for s in eligible}
        ordered = lambda k: (queue.items[queue.pending[k][0]]["ordinal"], queue.pending[k][0])
        while eligible and groups:
            slot = min(eligible, key=lambda s: (
                len(choices[s] & groups) or len(groups) + 1, load[s[1] % lanes], s[1]
            ))
            eligible.remove(slot)
            lane = slot[1] % lanes
            options = []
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
                rank = (-score, not hit, active[key], -count, *ordered(key))
                options.append((rank, key, duration, setup, hit))
            if not options:
                continue
            rank, key, duration, setup, hit = min(options)
            reason = "hit" if hit else ("split" if active[key] else "cold")
            if emit is not None:
                emit(dict(worker_id=slot[1], choice=reason, group_id=key[2], predicted_s=duration + setup,
                          priority_s=-rank[0], build_s=setup, projected_units=units[key],
                          active=active[key], lane=lane, lane_work_s=load[lane],
                          batch_curve=curve.trace() if curve else None))
            active[key] += 1
            load[lane] += duration + setup
            release[key].append(duration + setup)
            bind(slot, key, reason)
