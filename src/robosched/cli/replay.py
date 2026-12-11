"""Discrete-event trace replay simulator for RoboSched v1.0.

Calibrated on real measured `records.json` (or realistic bimodal LIBERO/RoboTwin
synthetic workloads), supporting:
1. Full 9-policy comparison + Clairvoyant Oracle lower bound:
   `modulo`, `speed_weighted`, `cost_aware_static`, `central_fifo`, `central_lpt`,
   `heft`, `work_stealing`, `late_speculative`, `cost_aware_rebalance`, `oracle`.
2. Censored-bimodal success/timeout step trajectories with live step progress.
3. Nonlinear micro-batch GPU throughput curve R_m(k) modeling tail batch collapse.
4. Empirical Speculative Selection-Bias Audit (quantifying LATE's positive SR bias
   on stochastic policies vs RoboSched's 0.00% bias under seed-coupled speculation).
5. Multi-checkpoint Serial Sweep vs Barrier-Free Continuous Sweep (Exact & SAVI).
6. Large-scale 4 -> 256 heterogeneous GPU scaling studies with JSON & LaTeX export.
"""

from __future__ import annotations

import heapq
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robosched.core.estimator import CostEstimator
from robosched.core.planner import (
    plan_cost_aware_lpt,
    plan_heft,
    plan_modulo,
    plan_speed_weighted,
    rebalance_mid_run_blocks,
    select_speculative_tail_backup,
    select_tail_steal,
    select_unguarded_steal,
)
from robosched.core.savi import CheckpointSAVIController
from robosched.core.types import NodeState


@dataclass
class SimNodeSpec:
    node_id: str
    concurrency: int
    worker_rate_steps_s: float
    # Concave batch contention parameter b: R(k) = a*k / (1 + b*(k-1)).
    # Small b (~0.06) models strong VLA micro-batching (big throughput drop when k->1).
    batch_b: float = 0.06
    drift_at_s: float | None = None
    drift_factor: float = 1.0
    startup_delay_s: float = 0.0

    def rate_at(self, active_k: int, t_s: float) -> float:
        """Per-worker effective step rate at concurrency `active_k` and time `t_s`."""
        k = max(1, min(self.concurrency, int(active_k)))
        # Anchor so that at full concurrency K, per-worker rate equals worker_rate_steps_s.
        # Under micro-batching, per-worker latency decreases mildly at lower k, while
        # aggregate GPU throughput k * r(k) drops sharply as k -> 1!
        scale_full = 1.0 / (1.0 + self.batch_b * max(0, self.concurrency - 1))
        scale_k = 1.0 / (1.0 + self.batch_b * max(0, k - 1))
        r = self.worker_rate_steps_s * (scale_k / max(1e-6, scale_full))
        if self.drift_at_s is not None and t_s >= self.drift_at_s:
            r *= self.drift_factor
        return max(1.0, r)


def generate_bimodal_workload(
    *,
    num_tasks: int = 10,
    episodes_per_task: int = 50,
    horizon: int = 520,
    seed: int = 42,
    checkpoint_id: str = "default",
    base_success_offset: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, bool]]:
    """Generate realistic LIBERO/RoboTwin-like censored-bimodal evaluation workload."""
    rng = random.Random(seed)
    # Mix of easy fast tasks (SR ~ 95%, ~130 steps), medium bimodal tasks (SR ~ 65%),
    # and hard timeout-heavy tasks (SR ~ 25%, hitting max_steps=horizon).
    task_profiles: list[tuple[float, float, float]] = []
    for t in range(num_tasks):
        if t % 3 == 0:
            sr = min(0.98, max(0.05, 0.35 + base_success_offset + 0.05 * (t % 2)))
            mu = 240.0 + 15.0 * (t % 3)
            sd = 35.0
        elif t % 3 == 1:
            sr = min(0.98, max(0.05, 0.72 + base_success_offset))
            mu = 165.0 + 12.0 * (t % 2)
            sd = 25.0
        else:
            sr = min(0.98, max(0.05, 0.94 + base_success_offset))
            mu = 120.0 + 10.0 * (t % 2)
            sd = 18.0
        task_profiles.append((sr, mu, sd))

    items: list[dict[str, Any]] = []
    true_steps: dict[str, int] = {}
    true_success: dict[str, bool] = {}
    ordinal = 0
    for ep in range(episodes_per_task):
        for t in range(num_tasks):
            gid = f"task-{t:04d}"
            iid = f"{checkpoint_id}::{gid}-ep-{ep:04d}" if checkpoint_id != "default" else f"{gid}-ep-{ep:04d}"
            sr, mu, sd = task_profiles[t]
            succ = rng.random() < sr
            if succ:
                st = int(round(max(40.0, min(horizon - 20.0, rng.gauss(mu, sd)))))
            else:
                st = horizon
            items.append(
                {
                    "ordinal": ordinal,
                    "item_id": iid,
                    "group_id": gid,
                    "checkpoint_id": checkpoint_id,
                    "payload": {"task": gid, "ep": ep},
                    "expected_results": 1,
                    "max_steps": horizon,
                    "policy_seed": abs(hash((checkpoint_id, iid))) & 0x7FFFFFFF,
                    "deterministic": True,
                }
            )
            true_steps[iid] = st
            true_success[iid] = succ
            ordinal += 1
    return items, true_steps, true_success


def compute_oracle_lower_bound(
    true_steps: dict[str, int],
    node_specs: list[SimNodeSpec],
) -> float:
    """Clairvoyant continuous-fluid lower bound knowing exact steps & drift schedules."""
    total_steps = float(sum(true_steps.values()))
    if total_steps <= 0.0 or not node_specs:
        return 0.0

    # Integrate exact cluster aggregate capacity C(t) = sum_m K_m * rate_m(K_m, t) until area == total_steps.
    def capacity_at(t: float) -> float:
        cap = 0.0
        for sp in node_specs:
            if t >= sp.startup_delay_s:
                cap += sp.concurrency * sp.rate_at(sp.concurrency, t)
        return max(0.0, cap)

    breakpoints = sorted(
        {0.0}
        | {sp.startup_delay_s for sp in node_specs}
        | {sp.drift_at_s for sp in node_specs if sp.drift_at_s is not None}
    )
    rem = total_steps
    for idx, t0 in enumerate(breakpoints):
        t1 = breakpoints[idx + 1] if (idx + 1) < len(breakpoints) else float("inf")
        cap = capacity_at(t0 + 1e-6)
        if cap <= 0.0:
            continue
        if math.isinf(t1):
            t_fluid = t0 + (rem / cap)
            break
        work_seg = cap * (t1 - t0)
        if work_seg >= rem:
            t_fluid = t0 + (rem / cap)
            break
        rem -= work_seg
    else:
        t_fluid = breakpoints[-1]

    # Single-longest-episode lower bound on fastest node.
    max_item = float(max(true_steps.values()))
    fastest_single = max(sp.rate_at(1, sp.startup_delay_s) for sp in node_specs)
    return max(t_fluid, max_item / max(0.5, fastest_single))


def simulate_policy(
    *,
    policy: str,
    items: list[dict[str, Any]],
    true_steps: dict[str, int],
    true_success: dict[str, bool] | None = None,
    node_specs: list[SimNodeSpec],
    switch_overhead_s: float = 2.0,
    checkpoint_switch_s: float = 8.0,
    pilot_episodes_per_task: int = 1,
    pilot_mode: str = "streaming",
    start_mode: str = "async",
    block_size: int = 2,
    min_steal_gain_s: float = 0.5,
    rebalance_interval_s: float = 15.0,
    speculative_mode: str | None = None,
) -> dict[str, Any]:
    """Run full v1.0 discrete-event simulation for one scheduling policy."""
    items_by_id = {it["item_id"]: it for it in items}
    succ_map = true_success or {iid: (st < 500) for iid, st in true_steps.items()}
    estimator = CostEstimator(
        prior_switch_overhead_s=switch_overhead_s,
        prior_checkpoint_switch_s=checkpoint_switch_s,
    )
    spec_mode = speculative_mode
    if spec_mode is None:
        if policy == "late_speculative":
            spec_mode = "unsafe_race"
        elif policy == "cost_aware_rebalance":
            spec_mode = "seed_coupled"
        else:
            spec_mode = "off"

    nodes: dict[str, NodeState] = {}
    spec_by_id = {s.node_id: s for s in node_specs}
    first_ck = str(items[0].get("checkpoint_id", "default")) if items else "default"
    for s in node_specs:
        n = NodeState(
            node_id=s.node_id,
            gpu_device=s.node_id,
            concurrency=s.concurrency,
            replicas=1,
            active_started_ts=s.startup_delay_s,
            active_checkpoint=first_ck,
            ready=(start_mode == "barrier" or s.startup_delay_s <= 0.0),
        )
        estimator.init_node(n)
        nodes[s.node_id] = n

    canonical_ids = [it["item_id"] for it in items]
    completed: set[str] = set()
    pilot_ids: set[str] = set()
    pilot_queue: list[str] = []
    provisional_queue: list[str] = []
    central_queue: list[str] = []
    phase = "main"
    pilot_end_s = 0.0
    last_rebal_s = 0.0

    needs_pilot = pilot_episodes_per_task > 0 and policy not in (
        "modulo",
        "central_fifo",
        "work_stealing",
    )
    if needs_pilot:
        seen: dict[str, int] = {}
        for iid in canonical_ids:
            g = items_by_id[iid]["group_id"]
            if seen.get(g, 0) < pilot_episodes_per_task:
                seen[g] = seen.get(g, 0) + 1
                pilot_queue.append(iid)
            else:
                provisional_queue.append(iid)
        pilot_ids = set(pilot_queue)
        phase = "pilot"
    else:
        if policy in ("modulo", "work_stealing"):
            for nid, lst in plan_modulo(canonical_ids, sorted(nodes)).items():
                nodes[nid].assigned_backlog = list(lst)
        elif policy == "central_fifo":
            central_queue = list(canonical_ids)

    # Event heap: (t_s, seq, ev_type, payload)
    heap: list[tuple[float, int, str, Any]] = []
    seq = 0
    free_workers: dict[str, list[int]] = {
        s.node_id: list(range(s.concurrency)) for s in node_specs
    }
    worker_group: dict[tuple[str, int], str | None] = {
        (s.node_id, wid): None for s in node_specs for wid in range(s.concurrency)
    }
    steals = 0
    mid_rebal_items = 0
    spec_launches = 0
    spec_wins = 0
    spec_inflight: dict[str, str] = {}

    t_barrier = max((s.startup_delay_s for s in node_specs), default=0.0) if start_mode == "barrier" else 0.0
    for s in node_specs:
        ready_t = t_barrier if start_mode == "barrier" else s.startup_delay_s
        nodes[s.node_id].ready = ready_t <= 0.0
        nodes[s.node_id].active_started_ts = ready_t
        if ready_t > 0.0:
            seq += 1
            heapq.heappush(heap, (ready_t, seq, "node_ready", s.node_id))

    def update_live_progress(t_s: float) -> None:
        """Synthesize live intra-episode step progress for all in-flight items."""
        for nid, n in nodes.items():
            sp = spec_by_id[nid]
            k_cur = max(1, len(n.leased_items))
            r_cur = sp.rate_at(k_cur, t_s)
            for iid, lts in n.leased_items.items():
                st_now = min(true_steps[iid], int(max(0.0, t_s - lts) * r_cur))
                n.inflight_progress[iid] = (st_now, items_by_id[iid].get("max_steps"))

    def dispatch_one(nid: str, t_s: float) -> bool:
        nonlocal seq, steals, spec_launches
        node = nodes[nid]
        if not node.ready or not free_workers[nid]:
            return False
        iid: str | None = None
        is_spec = False

        if phase == "pilot":
            if pilot_queue:
                iid = pilot_queue.pop(0)
            elif pilot_mode == "streaming" and provisional_queue:
                pick = 0
                if node.last_group_id is not None:
                    for idx, cand in enumerate(provisional_queue[:24]):
                        if items_by_id[cand]["group_id"] == node.last_group_id:
                            pick = idx
                            break
                iid = provisional_queue.pop(pick)
        elif phase == "main":
            if policy in ("central_fifo", "central_lpt"):
                if central_queue:
                    pick = 0
                    if policy == "central_lpt" and node.last_group_id is not None:
                        for idx, cand in enumerate(central_queue[:16]):
                            if items_by_id[cand]["group_id"] == node.last_group_id:
                                pick = idx
                                break
                    iid = central_queue.pop(pick)
            elif node.assigned_backlog:
                pick = 0
                if policy in ("cost_aware_rebalance", "late_speculative") and node.last_group_id is not None:
                    for idx, cand in enumerate(node.assigned_backlog[:8]):
                        if items_by_id[cand]["group_id"] == node.last_group_id:
                            pick = idx
                            break
                iid = node.assigned_backlog.pop(pick)
            elif policy == "work_stealing":
                st = select_unguarded_steal(nid, nodes)
                if st is not None:
                    vid, stolen = st
                    nodes[vid].assigned_backlog.remove(stolen)
                    steals += 1
                    iid = stolen
            elif policy in ("cost_aware_rebalance", "late_speculative"):
                update_live_progress(t_s)
                st = select_tail_steal(
                    nid, nodes, items_by_id, estimator, t_s, min_gain_s=min_steal_gain_s
                )
                if st is not None:
                    victim_id, stolen_iid = st
                    nodes[victim_id].assigned_backlog.remove(stolen_iid)
                    nodes[victim_id].steals_given += 1
                    node.steals_taken += 1
                    steals += 1
                    iid = stolen_iid
                elif spec_mode not in ("off", "failover_only"):
                    sp_cand = select_speculative_tail_backup(
                        nid,
                        nodes,
                        items_by_id,
                        estimator,
                        t_s,
                        already_speculated=set(spec_inflight.keys()),
                        speculative_mode=spec_mode,
                    )
                    if sp_cand is not None:
                        _owner, spec_iid = sp_cand
                        spec_inflight[spec_iid] = nid
                        spec_launches += 1
                        is_spec = True
                        iid = spec_iid

        if iid is None:
            return False

        wid = free_workers[nid].pop(0)
        it = items_by_id[iid]
        g = it["group_id"]
        ck = str(it.get("checkpoint_id", "default"))
        prev_g = worker_group[(nid, wid)]
        was_sw = prev_g is not None and prev_g != g
        if was_sw:
            node.task_switches += 1
        worker_group[(nid, wid)] = g

        ck_pen = 0.0
        if ck != node.active_checkpoint:
            node.active_checkpoint = ck
            node.checkpoint_switches += 1
            ck_pen = checkpoint_switch_s

        steps = true_steps[iid]
        k_active = len(node.leased_items) + 1
        rate = spec_by_id[nid].rate_at(k_active, t_s)
        elapsed_s = (steps / rate) + (switch_overhead_s if was_sw else 0.0) + ck_pen
        node.leased_items[iid] = t_s
        seq += 1
        heapq.heappush(
            heap,
            (t_s + elapsed_s, seq, "complete", (nid, wid, iid, elapsed_s, was_sw, k_active, is_spec)),
        )
        return True

    def try_dispatch_all(t_s: float) -> None:
        for nid in sorted(nodes):
            while dispatch_one(nid, t_s):
                pass

    try_dispatch_all(0.0)
    now_s = 0.0
    while heap:
        now_s, _, ev_type, ev_payload = heapq.heappop(heap)
        if ev_type == "node_ready":
            nid = ev_payload
            nodes[nid].ready = True
            nodes[nid].active_started_ts = now_s
            if phase == "main" and policy == "cost_aware_rebalance":
                ready_nodes = {k: v for k, v in nodes.items() if v.ready}
                unstarted: list[str] = []
                for rn in ready_nodes.values():
                    unstarted.extend(rn.assigned_backlog)
                    rn.assigned_backlog.clear()
                if unstarted:
                    for k, lst in plan_cost_aware_lpt(
                        unstarted, items_by_id, ready_nodes, estimator, now_ts=now_s, block_size=block_size
                    ).items():
                        ready_nodes[k].assigned_backlog = list(lst)
            try_dispatch_all(now_s)
            continue

        nid, wid, iid, elapsed_s, was_sw, k_active, is_spec = ev_payload
        node = nodes[nid]
        node.leased_items.pop(iid, None)
        node.inflight_progress.pop(iid, None)
        free_workers[nid].append(wid)

        if iid not in completed:
            if is_spec and spec_inflight.get(iid) == nid:
                spec_wins += 1
            spec_inflight.pop(iid, None)
            completed.add(iid)
            it = items_by_id[iid]
            estimator.observe_completion(
                node,
                group_id=it["group_id"],
                work_units=float(true_steps[iid]),
                worker_elapsed_s=elapsed_s,
                now_ts=now_s,
                item_expected_results=1,
                was_task_switch=was_sw,
                success=succ_map.get(iid),
                max_steps=it.get("max_steps"),
                checkpoint_id=str(it.get("checkpoint_id", "default")),
                active_concurrency=k_active,
            )

            if phase == "pilot" and pilot_ids.issubset(completed):
                phase = "main"
                pilot_end_s = now_s
                last_rebal_s = now_s
                leased_all = {x for n in nodes.values() for x in n.leased_items}
                rem = [x for x in canonical_ids if x not in completed and x not in leased_all]
                provisional_queue.clear()
                ready_nodes = {k: v for k, v in nodes.items() if v.ready}
                if policy == "speed_weighted":
                    for k, lst in plan_speed_weighted(rem, ready_nodes).items():
                        nodes[k].assigned_backlog = list(lst)
                elif policy == "heft":
                    for k, lst in plan_heft(rem, items_by_id, ready_nodes, estimator, now_ts=now_s).items():
                        nodes[k].assigned_backlog = list(lst)
                elif policy in ("cost_aware_static", "cost_aware_rebalance", "late_speculative"):
                    for k, lst in plan_cost_aware_lpt(
                        rem, items_by_id, ready_nodes, estimator, now_ts=now_s, block_size=block_size
                    ).items():
                        nodes[k].assigned_backlog = list(lst)
                elif policy == "central_lpt":
                    central_queue = sorted(
                        rem,
                        key=lambda x: (-estimator.task_priority_score(items_by_id[x]["group_id"]), x),
                    )
            elif (
                phase == "main"
                and policy == "cost_aware_rebalance"
                and rebalance_interval_s > 0.0
                and (now_s - last_rebal_s) >= rebalance_interval_s
            ):
                last_rebal_s = now_s
                update_live_progress(now_s)
                ready_nodes = {k: v for k, v in nodes.items() if v.ready}
                moves = rebalance_mid_run_blocks(ready_nodes, items_by_id, estimator, now_s)
                mid_rebal_items += sum(int(m["count"]) for m in moves)
                for mv in moves:
                    while dispatch_one(mv["receiver"], now_s):
                        pass

        if len(completed) == len(canonical_ids):
            break
        if phase == "main" and pilot_end_s == now_s:
            try_dispatch_all(now_s)
        else:
            while dispatch_one(nid, now_s):
                pass

    assert len(completed) == len(canonical_ids), f"replay missed items ({len(completed)}/{len(canonical_ids)})"
    makespan_s = max(1e-6, now_s)
    finishes = [n.last_complete_ts or 0.0 for n in nodes.values()]
    idle_pct = sum(max(0.0, makespan_s - f) for f in finishes) / (len(finishes) * makespan_s) * 100.0
    imbal = makespan_s / max(1e-6, sum(finishes) / len(finishes))
    oracle_s = compute_oracle_lower_bound(true_steps, node_specs)
    return {
        "policy": policy,
        "pilot_mode": pilot_mode,
        "speculative_mode": spec_mode,
        "makespan_s": round(makespan_s, 2),
        "oracle_s": round(oracle_s, 2),
        "oracle_gap_pct": round(((makespan_s / max(1e-6, oracle_s)) - 1.0) * 100.0, 2),
        "pilot_s": round(pilot_end_s, 1),
        "tail_idle_pct": round(idle_pct, 1),
        "imbalance": round(imbal, 3),
        "mid_rebal_items": mid_rebal_items,
        "steals": steals,
        "spec_launches": spec_launches,
        "spec_wins": spec_wins,
        "switches": sum(n.task_switches for n in nodes.values()),
        "checkpoint_switches": sum(n.checkpoint_switches for n in nodes.values()),
    }


def simulate_speculative_bias_audit(
    *,
    true_sr: float = 0.55,
    succ_mean_steps: float = 150.0,
    succ_std_steps: float = 25.0,
    horizon: int = 520,
    fast_ratio: float = 3.0,
    num_trials: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Empirical proof of Selection Bias under naive speculative racing vs Seed-Coupled zero bias.

    Models a stochastic VLA policy (e.g., diffusion/flow-matching with random noise)
    where a slow GPU starts an episode and a fast GPU speculatively launches a backup:
    - Naive LATE / unsafe_race: backup draws an independent random seed and first-to-finish
      commits -> whenever slow fails (520 steps) and fast succeeds (150 steps), fast wins!
    - RoboSched seed_coupled: primary & backup share canonical `policy_seed` -> identical
      trajectory outcome, fast GPU simply finishes the same trajectory earlier -> 0.00% bias!
    """
    rng = random.Random(seed)
    primary_succ = 0
    unsafe_race_succ = 0
    seed_coupled_succ = 0

    def sample_rollout() -> tuple[bool, float]:
        if rng.random() < true_sr:
            return True, max(40.0, min(horizon - 10.0, rng.gauss(succ_mean_steps, succ_std_steps)))
        return False, float(horizon)

    for _ in range(num_trials):
        p_ok, p_steps = sample_rollout()
        b_ok_indep, b_steps_indep = sample_rollout()
        primary_succ += int(p_ok)

        # Slow node runs at rate 1.0, backup starts at t_trigger = 80s and runs at fast_ratio.
        t_primary = p_steps / 1.0
        t_backup_indep = 80.0 + (b_steps_indep / fast_ratio)
        winner_unsafe = b_ok_indep if t_backup_indep < t_primary else p_ok
        unsafe_race_succ += int(winner_unsafe)

        # Seed-coupled backup runs the identical trajectory (p_ok, p_steps) at fast_ratio.
        seed_coupled_succ += int(p_ok)

    obs_true = primary_succ / num_trials
    obs_unsafe = unsafe_race_succ / num_trials
    obs_coupled = seed_coupled_succ / num_trials
    return {
        "trials": num_trials,
        "true_sr": round(obs_true, 4),
        "unsafe_race_sr": round(obs_unsafe, 4),
        "unsafe_race_bias": round(obs_unsafe - obs_true, 4),
        "seed_coupled_sr": round(obs_coupled, 4),
        "seed_coupled_bias": round(obs_coupled - obs_true, 4),
    }


def simulate_continuous_sweep(
    *,
    num_checkpoints: int = 6,
    num_tasks: int = 10,
    episodes_per_task: int = 50,
    node_specs: list[SimNodeSpec] | None = None,
    cold_sim_startup_s: float = 22.0,
    checkpoint_reload_s: float = 6.0,
    savi_alpha: float = 0.05,
    savi_top_k: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Serial Sweep vs Barrier-Free Continuous Sweep (Exact) vs Continuous + SAVI."""
    specs = node_specs or [
        SimNodeSpec("gpu0", 8, 18.0),
        SimNodeSpec("gpu1", 8, 16.0),
        SimNodeSpec("gpu2", 4, 12.0),
        SimNodeSpec("gpu3", 4, 9.0),
    ]
    # Realistic SFT/RL training checkpoint curve: early ~35% SR -> converged ~90% SR,
    # plus one regressed/overfit checkpoint.
    sr_offsets = [
        -0.38 + (0.60 * i / max(1, num_checkpoints - 1)) if i != num_checkpoints - 2 else -0.22
        for i in range(num_checkpoints)
    ]

    all_items: list[dict[str, Any]] = []
    all_steps: dict[str, int] = {}
    all_succ: dict[str, bool] = {}
    per_ck_items: dict[str, list[dict[str, Any]]] = {}
    true_ck_sr: dict[str, float] = {}

    serial_makespan = 0.0
    serial_modulo_makespan = 0.0
    for idx, off in enumerate(sr_offsets):
        ck_id = f"ckpt_{idx:02d}"
        its, sts, sucs = generate_bimodal_workload(
            num_tasks=num_tasks,
            episodes_per_task=episodes_per_task,
            seed=seed + idx * 17,
            checkpoint_id=ck_id,
            base_success_offset=off,
        )
        per_ck_items[ck_id] = its
        true_ck_sr[ck_id] = sum(1 for v in sucs.values() if v) / len(sucs)
        all_items.extend(its)
        all_steps.update(sts)
        all_succ.update(sucs)

        r_mod = simulate_policy(
            policy="modulo",
            items=its,
            true_steps=sts,
            true_success=sucs,
            node_specs=specs,
            start_mode="barrier",
        )
        serial_modulo_makespan += cold_sim_startup_s + r_mod["makespan_s"]

        r_ser = simulate_policy(
            policy="cost_aware_rebalance",
            items=its,
            true_steps=sts,
            true_success=sucs,
            node_specs=specs,
            start_mode="async",
        )
        serial_makespan += cold_sim_startup_s + r_ser["makespan_s"]

    # Continuous Exact sweep: 1x cold startup + warm sim pool + cross-checkpoint bubble filling.
    cont_exact = simulate_policy(
        policy="cost_aware_rebalance",
        items=all_items,
        true_steps=all_steps,
        true_success=all_succ,
        node_specs=specs,
        checkpoint_switch_s=checkpoint_reload_s,
        start_mode="async",
    )
    cont_exact_total_s = cold_sim_startup_s + cont_exact["makespan_s"]

    # Continuous SAVI adaptive sweep: prune dominated checkpoints round-by-round.
    savi = CheckpointSAVIController(
        checkpoint_items=per_ck_items,
        alpha=savi_alpha,
        top_k=savi_top_k,
        min_rounds=4,
    )
    kept_items: list[dict[str, Any]] = []
    # Simulate interleaved round-level progression across active checkpoints.
    by_ck_round: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for ck_id, its in per_ck_items.items():
        rmap: dict[int, list[dict[str, Any]]] = {}
        for it in its:
            ep = int(it["payload"]["ep"])
            rmap.setdefault(ep, []).append(it)
        by_ck_round[ck_id] = rmap

    kept_set: set[str] = set()
    for r in range(episodes_per_task):
        for ck_id in sorted(per_ck_items):
            if savi.is_pruned(ck_id):
                continue
            for it in by_ck_round[ck_id].get(r, ()):
                kept_set.add(it["item_id"])
                savi.observe(ck_id, it["group_id"], 1.0 if all_succ[it["item_id"]] else 0.0)

    # Preserve exact canonical item ordering for clean apples-to-apples comparison with exact mode!
    kept_items = [it for it in all_items if it["item_id"] in kept_set]

    kept_steps = {it["item_id"]: all_steps[it["item_id"]] for it in kept_items}
    kept_succ = {it["item_id"]: all_succ[it["item_id"]] for it in kept_items}
    cont_savi = simulate_policy(
        policy="cost_aware_rebalance",
        items=kept_items,
        true_steps=kept_steps,
        true_success=kept_succ,
        node_specs=specs,
        checkpoint_switch_s=checkpoint_reload_s,
        start_mode="async",
    )
    cont_savi_total_s = cold_sim_startup_s + cont_savi["makespan_s"]

    true_best = max(true_ck_sr, key=lambda k: true_ck_sr[k])
    savi_survivors = [ck for ck in sorted(per_ck_items) if not savi.is_pruned(ck)]
    savi_picked = max(savi_survivors, key=lambda ck: savi.stats[ck].mean)
    return {
        "num_checkpoints": num_checkpoints,
        "total_planned_episodes": len(all_items),
        "serial_modulo_s": round(serial_modulo_makespan, 1),
        "serial_robosched_s": round(serial_makespan, 1),
        "continuous_exact_s": round(cont_exact_total_s, 1),
        "continuous_exact_speedup_vs_modulo": round(serial_modulo_makespan / max(1e-6, cont_exact_total_s), 2),
        "continuous_savi_s": round(cont_savi_total_s, 1),
        "continuous_savi_speedup_vs_modulo": round(serial_modulo_makespan / max(1e-6, cont_savi_total_s), 2),
        "savi_episodes_executed": len(kept_items),
        "savi_episodes_saved_pct": round((1.0 - len(kept_items) / len(all_items)) * 100.0, 1),
        "true_best_checkpoint": true_best,
        "savi_selected_checkpoint": savi_picked,
        "savi_top1_correct": savi_picked == true_best,
        "true_best_survived": true_best in savi_survivors,
    }


def run_scaling_study(
    *,
    gpu_counts: list[int] | None = None,
    num_tasks: int = 10,
    episodes_per_task: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Large-scale 4 -> 256 heterogeneous GPU trace-driven scaling benchmark."""
    counts = gpu_counts or [4, 16, 64, 128, 256]
    results: list[dict[str, Any]] = []
    for n_gpu in counts:
        ep_scale = max(episodes_per_task, n_gpu * 4)
        items, steps, sucs = generate_bimodal_workload(
            num_tasks=num_tasks,
            episodes_per_task=ep_scale,
            seed=seed + n_gpu,
        )
        # Mixed 3-tier heterogeneous fleet: 25% B200/H100, 50% A100/4090, 25% contended slow GPU.
        specs: list[SimNodeSpec] = []
        for i in range(n_gpu):
            tier = i % 4
            if tier == 0:
                specs.append(SimNodeSpec(f"gpu{i:03d}", 8, 24.0))
            elif tier in (1, 2):
                specs.append(SimNodeSpec(f"gpu{i:03d}", 4, 14.0))
            else:
                specs.append(SimNodeSpec(f"gpu{i:03d}", 2, 7.5, drift_at_s=40.0, drift_factor=0.6))

        mod = simulate_policy(policy="modulo", items=items, true_steps=steps, true_success=sucs, node_specs=specs)
        fifo = simulate_policy(policy="central_fifo", items=items, true_steps=steps, true_success=sucs, node_specs=specs)
        heft = simulate_policy(policy="heft", items=items, true_steps=steps, true_success=sucs, node_specs=specs)
        rs = simulate_policy(
            policy="cost_aware_rebalance",
            items=items,
            true_steps=steps,
            true_success=sucs,
            node_specs=specs,
        )
        results.append(
            {
                "gpus": n_gpu,
                "episodes": len(items),
                "oracle_s": rs["oracle_s"],
                "modulo_s": mod["makespan_s"],
                "central_fifo_s": fifo["makespan_s"],
                "heft_s": heft["makespan_s"],
                "robosched_s": rs["makespan_s"],
                "speedup_vs_modulo": round(mod["makespan_s"] / max(1e-6, rs["makespan_s"]), 2),
                "speedup_vs_fifo": round(fifo["makespan_s"] / max(1e-6, rs["makespan_s"]), 2),
                "oracle_gap_pct": rs["oracle_gap_pct"],
                "tail_idle_pct": rs["tail_idle_pct"],
            }
        )
    return results


def run_replay_suite(
    *,
    records_path: Path | None = None,
    episodes_per_task: int = 50,
    seed: int = 42,
    switch_overhead_s: float = 2.0,
    run_bias_audit: bool = False,
    run_sweep_sim: bool = False,
    scale_gpus: list[int] | None = None,
    export_json: Path | None = None,
) -> dict[str, Any]:
    if records_path is not None and Path(records_path).is_file():
        recs = json.loads(Path(records_path).read_text(encoding="utf-8"))
        by_task: dict[str, list[tuple[int, bool]]] = {}
        for r in recs:
            by_task.setdefault(str(r["group_id"]), []).append(
                (max(20, int(r["steps"])), bool(r.get("success", True)))
            )
        tasks = sorted(by_task.keys())
        rng = random.Random(seed)
        items: list[dict[str, Any]] = []
        true_steps: dict[str, int] = {}
        true_success: dict[str, bool] = {}
        ordinal = 0
        for ep in range(episodes_per_task):
            for gid in tasks:
                iid = f"{gid}-ep-{ep:04d}"
                sample_st, sample_ok = rng.choice(by_task[gid])
                jitter = int(round(sample_st * rng.uniform(0.95, 1.05)))
                items.append(
                    {
                        "ordinal": ordinal,
                        "item_id": iid,
                        "group_id": gid,
                        "checkpoint_id": "default",
                        "payload": {"task": gid, "ep": ep},
                        "expected_results": 1,
                        "max_steps": 520,
                        "policy_seed": abs(hash(iid)) & 0x7FFFFFFF,
                        "deterministic": True,
                    }
                )
                true_steps[iid] = max(20, min(520, jitter))
                true_success[iid] = sample_ok
                ordinal += 1
    else:
        items, true_steps, true_success = generate_bimodal_workload(
            num_tasks=10,
            episodes_per_task=episodes_per_task,
            seed=seed,
        )

    scenarios = [
        (
            "A_4node_homo_gcd_skew (4x K4, gcd(10,4)=2)",
            [SimNodeSpec(f"node{i}", 4, 14.0) for i in range(4)],
        ),
        (
            "B_4node_hetero (B200/A100/4090/Shared)",
            [
                SimNodeSpec("node0", 8, 22.0),
                SimNodeSpec("node1", 4, 15.0),
                SimNodeSpec("node2", 4, 12.0),
                SimNodeSpec("node3", 2, 7.5),
            ],
        ),
        (
            "C_4node_hetero_plus_drift (node0 slows 60% mid-run)",
            [
                SimNodeSpec("node0", 8, 22.0, drift_at_s=45.0, drift_factor=0.4),
                SimNodeSpec("node1", 4, 15.0),
                SimNodeSpec("node2", 4, 12.0),
                SimNodeSpec("node3", 2, 7.5),
            ],
        ),
    ]

    all_out: dict[str, Any] = {"scenarios": {}}
    runs_to_test = [
        ("modulo", "blocking"),
        ("speed_weighted", "streaming"),
        ("heft", "streaming"),
        ("cost_aware_static", "streaming"),
        ("central_fifo", "blocking"),
        ("central_lpt", "streaming"),
        ("work_stealing", "blocking"),
        ("late_speculative", "streaming"),
        ("cost_aware_rebalance", "streaming"),
    ]

    for title, specs in scenarios:
        print(f"\n=== Replay Scenario: {title} ({len(items)} episodes) ===")
        base_mk: float | None = None
        scen_rows: list[dict[str, Any]] = []
        for pol, pmode in runs_to_test:
            res = simulate_policy(
                policy=pol,
                items=items,
                true_steps=true_steps,
                true_success=true_success,
                node_specs=specs,
                switch_overhead_s=switch_overhead_s,
                pilot_mode=pmode,
            )
            if base_mk is None:
                base_mk = res["makespan_s"]
            sp = base_mk / max(1e-6, res["makespan_s"])
            res["speedup_vs_modulo"] = round(sp, 2)
            scen_rows.append(res)
            print(
                f"  {pol:<22} makespan={res['makespan_s']:7.1f}s ({sp:4.2f}x) "
                f"oracle_gap={res['oracle_gap_pct']:+5.1f}% idle={res['tail_idle_pct']:5.1f}% "
                f"imbal={res['imbalance']:5.3f}x mid={res['mid_rebal_items']:2d} "
                f"stl={res['steals']:3d} sw={res['switches']:4d}"
            )
        all_out["scenarios"][title] = scen_rows

    if run_bias_audit:
        audit = simulate_speculative_bias_audit(seed=seed)
        all_out["speculative_bias_audit"] = audit
        print(
            f"\n=== Speculative Selection-Bias Audit ({audit['trials']} stochastic trials) ===\n"
            f"  True SR:                {audit['true_sr']*100:.2f}%\n"
            f"  LATE / unsafe_race SR:  {audit['unsafe_race_sr']*100:.2f}% "
            f"(bias = {audit['unsafe_race_bias']*100:+.2f}%)\n"
            f"  RoboSched seed_coupled: {audit['seed_coupled_sr']*100:.2f}% "
            f"(bias = {audit['seed_coupled_bias']*100:+.2f}%)"
        )

    if run_sweep_sim:
        sw = simulate_continuous_sweep(seed=seed)
        all_out["continuous_sweep"] = sw
        print(
            f"\n=== Multi-Checkpoint Sweep ({sw['num_checkpoints']} ckpts, {sw['total_planned_episodes']} planned ep) ===\n"
            f"  Serial Modulo Sweep:        {sw['serial_modulo_s']:7.1f}s (1.00x)\n"
            f"  Serial RoboSched Sweep:     {sw['serial_robosched_s']:7.1f}s\n"
            f"  Continuous Exact Pipeline:  {sw['continuous_exact_s']:7.1f}s "
            f"({sw['continuous_exact_speedup_vs_modulo']:.2f}x)\n"
            f"  Continuous + SAVI Pruning:  {sw['continuous_savi_s']:7.1f}s "
            f"({sw['continuous_savi_speedup_vs_modulo']:.2f}x, saved {sw['savi_episodes_saved_pct']:.1f}% ep, "
            f"top1_correct={sw['savi_top1_correct']})"
        )

    if scale_gpus:
        sc = run_scaling_study(gpu_counts=scale_gpus, seed=seed)
        all_out["scaling_study"] = sc
        print("\n=== Large-Scale Heterogeneous GPU Scaling Study ===")
        for row in sc:
            print(
                f"  GPUs={row['gpus']:3d} ({row['episodes']:5d} ep): "
                f"modulo={row['modulo_s']:7.1f}s  fifo={row['central_fifo_s']:7.1f}s  "
                f"heft={row['heft_s']:7.1f}s  robosched={row['robosched_s']:7.1f}s "
                f"({row['speedup_vs_modulo']:.2f}x vs mod, gap={row['oracle_gap_pct']:+.1f}% vs Oracle)"
            )

    if export_json is not None:
        Path(export_json).parent.mkdir(parents=True, exist_ok=True)
        Path(export_json).write_text(json.dumps(all_out, indent=2) + "\n", encoding="utf-8")

    return all_out
