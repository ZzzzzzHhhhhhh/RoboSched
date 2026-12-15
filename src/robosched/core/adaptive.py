"""Online predictions for native worker affinity. All model times are in seconds.

A lease has an unshared setup and a rollout. At q rollouts per replica,
the slowdown is either 1 + pressure * (q - 1) or a measured batch curve.
Only the first action of each projection is committed.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from math import isfinite
from statistics import median

from .batch_cost import BatchHistory


@dataclass(frozen=True)
class Job:
    group: tuple
    setup: float
    work: float


def project(
    running,
    pending,
    resident,
    slots,
    replicas,
    pressure,
    build,
    hold=(),
    *,
    curve=None,
    accounting=None,
):
    """Project a finite local queue with a deterministic greedy continuation.

    pending maps each group to a sequence of (reset, solo rollout) pairs.
    A held slot is skipped up to the next completion, not the next reset.
    The inputs belong to the caller. Never consume real leases here.
    """
    jobs = dict(running)
    warm = dict(resident)
    todo = {g: deque(xs) for g, xs in pending.items() if xs}
    now = 0.0
    builds = 0
    padded_s = 0.0
    while todo or jobs:
        if todo:
            active = Counter(j.group for j in jobs.values())
            free = [i for i in slots if i not in jobs and i not in hold]
            free.sort(key=lambda i: warm.get(i) not in todo)
            for i in free:
                if not todo:
                    break
                g = warm.get(i)
                cold = g not in todo
                if cold:
                    g = min(
                        todo, key=lambda k: (active[k], -len(todo[k]), -sum(todo[k][0]))
                    )
                reset, work = todo[g].popleft()
                if not todo[g]:
                    del todo[g]
                active[g] += 1
                builds += int(cold)
                jobs[i] = Job(g, reset + (build if cold else 0.0), work)
        if not jobs:
            # No legal wait without another worker making progress.
            return float("inf"), builds
        busy = Counter(i % replicas for i, j in jobs.items() if not j.setup)
        factors = {
            r: (curve.factor(n) if curve else 1.0 + pressure * (n - 1))
            for r, n in busy.items()
        }
        dt = min(j.setup or j.work * factors[i % replicas] for i, j in jobs.items())
        if curve is not None:
            padded_s += dt * sum(curve.waste_rate(n) for n in busy.values())
        now += dt
        for i, j in list(jobs.items()):
            if j.setup:
                jobs[i] = Job(j.group, max(0.0, j.setup - dt), j.work)
            else:
                left = j.work - dt / factors[i % replicas]
                if left <= 1e-8:
                    warm[i] = j.group
                    del jobs[i]
                    hold = ()
                else:
                    jobs[i] = Job(j.group, 0.0, left)
    if accounting is not None:
        accounting["padded_lane_s"] = padded_s
    return now, builds


def select_option(options, score):
    """Break microsecond ties in shortlist order, with wait last.

    Simultaneous events can accumulate in different orders. Floating-point
    error alone must never defer a lease for another polling interval.
    """
    minimum = min(map(score, options))
    return next(row for row in options if score(row) <= minimum + 1e-6)


def _recent():
    return deque(maxlen=32)


@dataclass
class Calibration:
    switches: deque = field(default_factory=_recent)
    initial: deque = field(default_factory=_recent)
    resets: deque = field(default_factory=_recent)
    solo: deque = field(default_factory=_recent)
    contention: deque = field(default_factory=_recent)
    seen: set = field(default_factory=set)

    def update(self, result, lease, peers):
        """Use only validated completions. The first scene includes process warmup."""
        meta = result.get("metadata") or {}
        sim = meta.get("robosched_sim") or {}
        service = meta.get("robosched_service") or {}
        steps = sum(r.get("steps", 0) for r in result["records"])
        if steps <= 0 or not sim:
            return
        build = float(sim["build_s"])
        elapsed = float(meta["elapsed_s"])
        wait = float(meta["inference_wait_s"])
        calls = int(sim["step_calls"])
        sim_step = float(sim["step_s"]) / max(1, calls)
        reset = float(sim["reset_s"]) + float(sim["set_init_state_s"])
        reset += max(0, calls - steps) * sim_step
        floor = min(
            wait, float(service.get("p10_s", 0)) * int(service.get("queries", 0))
        )
        if not service:
            floor = wait
        elif peers:
            # Under saturation even a short observed request includes queueing.
            # Bound the estimated service share by an equal share of the lane.
            floor = min(floor, max(0.0, elapsed - reset) / (peers + 1))
        # Include encoding, the control loop and auditing in the solo cost.
        base = max(sim_step, (elapsed - reset - wait + floor) / steps)
        if base <= 0 or not all(
            isfinite(x) and x >= 0
            for x in (build, elapsed, wait, reset, base, floor, lease, sim_step)
        ):
            return
        wid = result["worker_id"]
        if build > 0:
            # elapsed_s excludes the previous close, construction and dispatch.
            samples = self.switches if wid in self.seen else self.initial
            samples.append(max(build, lease - elapsed))
        self.seen.add(wid)
        self.resets.append(reset / max(1, len(result["records"])))
        self.solo.append(base)
        if peers > 0 and service and service["queries"] >= 3:
            self.contention.append(min(1.0, (wait - floor) / (peers * steps * base)))


class Controller:
    """Node-local counterfactuals with shared, unleased coordinator work."""

    def __init__(self, *, joint=False):
        self.joint = joint
        self.batches = defaultdict(BatchHistory)
        self.history = defaultdict(Calibration)
        self.cold = set()
        self.last_wait = {}

    def forget(self, node_id):
        self.history.pop(node_id, None)
        self.batches.pop(node_id, None)
        self.last_wait.pop(node_id, None)

    def observe(self, node, result, lease, routes):
        iid = result["item_id"]
        self.cold.discard(iid)
        replicas = max(1, node.replicas)
        peers = (
            sum(
                n == node.node_id and w % replicas == result["worker_id"] % replicas
                for n, w in routes.values()
            )
            - 1
        )
        try:
            self.history[node.node_id].update(result, lease, peers)
            if self.joint:
                self.batches[node.node_id].observe(result, peers)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            # Profiling is best effort. A missing or malformed optional timing
            # must never invalidate a durable result or strand its lease.
            return

    def dispatch(self, queue, node, estimator, now, idle, groups, want, bind, emit):
        nid = node.node_id
        replicas = max(1, node.replicas)
        history = self.history[nid]
        step_s = (
            median(history.solo)
            if history.solo
            else 1 / estimator.predict_worker_rate(node, 1)
        )
        curve = self.batches[nid].curve() if self.joint else None
        if curve:
            step_s = curve.step_s
        reset = median(history.resets) if history.resets else 0.0
        build = median(history.switches or history.initial or [0.0])
        pressure = median(history.contention) if history.contention else 0.0
        local = {w: iid for iid, (n, w) in queue.routes.items() if n == nid}
        warm = {i: queue.resident.get((nid, i)) for _, i in idle}
        busy = Counter(w % replicas for w in local)
        running = {}
        live = 0
        for i, iid in local.items():
            key = queue.key(iid)
            item = queue.items[iid]
            count = item.get("expected_results", 1)
            age = max(0.0, now - node.leased_items[iid])
            setup = reset * count + (build if iid in self.cold else 0.0)
            step, limit = node.inflight_progress.get(iid, (0, None))
            if step > 0 and count == 1:
                live += 1
                remaining = estimator.expected_remaining_units(
                    key[2],
                    step,
                    max_steps=limit or item.get("max_steps"),
                    checkpoint_id=key[0],
                )
                work = step_s * remaining
                setup = 0.0
            else:
                predicted = step_s * count * estimator.task_cost_units(key[2], key[0])
                n = busy[i % replicas]
                factor = curve.factor(n) if curve else 1.0 + pressure * (n - 1)
                work = max(0.10 * predicted, predicted - max(0.0, age - setup) / factor)
                setup = max(0.0, setup - age)
            running[i] = Job(key, setup, work)

        pending = {}
        for key, ids in queue.pending.items():
            if key not in groups:
                continue
            work = step_s * estimator.task_cost_units(key[2], key[0])
            pending[key] = [
                (reset * n, work * n)
                for iid in ids
                for n in [queue.items[iid].get("expected_results", 1)]
            ]
        # Never plan with slots withheld by throttling, draining or a smaller pull.
        load = Counter()
        for wid, job in running.items():
            load[wid % replicas] += job.work
        ready = sorted(
            warm, key=lambda i: (warm[i] not in pending, load[i % replicas], i)
        )[:want]
        slots = tuple(local) + tuple(ready)
        global_active = Counter(queue.key(iid) for iid in queue.routes)
        for pos, i in enumerate(ready):
            if not pending:
                break
            # Honor the last resident copy on another idle worker.
            protected = {warm[w] for w in ready[pos + 1 :]}
            available = [k for k in pending if k == warm[i] or k not in protected]
            if not available:
                continue
            available.sort(
                key=lambda k: (
                    bool(global_active[k]),
                    -len(pending[k]) * sum(pending[k][0]) / (1 + global_active[k]),
                )
            )
            candidates = []
            if warm[i] in available:
                candidates.append(warm[i])
            for shared in (False, True):
                options = [
                    k
                    for k in available
                    if bool(global_active[k]) == shared and k != warm[i]
                ]
                candidates.extend(options[:2])
            # Wait only for local owners when they can consume all remaining
            # groups. There is no dependency on another node's next pull.
            if (
                running
                and all(
                    any(job.group == k for job in running.values()) for k in pending
                )
                and warm[i] not in pending
            ):
                candidates.append(None)

            scores = []
            costs = {}
            for key in candidates:
                jobs = dict(running)
                todo = dict(pending)
                cold = key is not None and warm[i] != key
                if key is not None:
                    fixed, solo = pending[key][0]
                    jobs[i] = Job(key, fixed + (build if cold else 0.0), solo)
                    todo[key] = pending[key][1:]
                costs[key] = {"padded_lane_s": 0.0}
                makespan, extra = project(
                    jobs,
                    todo,
                    warm,
                    slots,
                    replicas,
                    pressure,
                    build,
                    hold=ready[pos:] if key is None else (),
                    curve=curve,
                    accounting=costs[key],
                )
                scores.append((makespan, extra + int(cold), key))
            # The continuation can hide a switch on a different worker. Require
            # an extra switch's worth of evidence to evict a usable environment
            # or duplicate a group while unserved groups are still available.
            has_hit = warm[i] in pending
            has_fresh = any(not global_active[k] for k in available)

            def score(row, i=i, has_hit=has_hit, has_fresh=has_fresh, costs=costs):
                span, builds, k = row
                if curve:
                    # Express speculative build and unoccupied GPU service in
                    # equivalent wall seconds. Underfill on the critical path
                    # has already reduced the rollout rate inside project().
                    return span + (build * builds + costs[k]["padded_lane_s"]) / len(
                        slots
                    )
                risky = (
                    k is not None
                    and k != warm[i]
                    and (has_hit or (has_fresh and global_active[k]))
                )
                return span + build * (0.25 * builds + int(bool(risky)))

            best, _, key = select_option(scores, score)
            reason = (
                "wait"
                if key is None
                else "hit"
                if warm[i] == key
                else "split"
                if global_active[key]
                else "cold"
            )
            signature = (i, tuple(local.values()), len(pending))
            if emit is not None and (
                key is not None or self.last_wait.get(nid) != signature
            ):
                emit(
                    {
                        "worker_id": i,
                        "choice": reason,
                        "group_id": key[2] if key else None,
                        "build_s": build,
                        "reset_s": reset,
                        "step_s": step_s,
                        "pressure": pressure,
                        "live": live,
                        "active": len(local),
                        "predicted_s": best,
                        **({"batch_curve": curve.trace()} if curve else {}),
                        "options": [
                            {
                                "group": k[2] if k else None,
                                "seconds": span,
                                "builds": n,
                                "adjusted_s": score((span, n, k)),
                                **(costs[k] if curve else {}),
                            }
                            for span, n, k in scores
                        ],
                    }
                )
            if key is None:
                self.last_wait[nid] = signature
                break
            self.last_wait.pop(nid, None)
            fixed, solo = pending[key].pop(0)
            if not pending[key]:
                del pending[key]
            if reason != "hit":
                self.cold.add(queue.pending[key][0])
                fixed += build
            running[i] = Job(key, fixed, solo)
            global_active[key] += 1
            bind((nid, i), key, reason)
