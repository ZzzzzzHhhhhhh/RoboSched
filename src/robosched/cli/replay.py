"""Discrete-event trace replay simulator driven by measured real-GPU `records.json`.

Allows fast, reproducible scaling studies (e.g. 500-5,000 episodes, 2-16 heterogeneous GPUs,
mid-run speed drift, blocking vs streaming pilot comparison) calibrated on real execution data.
"""

from __future__ import annotations

import heapq
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robosched.core.estimator import CostEstimator
from robosched.core.planner import (
    POLICIES,
    plan_cost_aware_lpt,
    plan_modulo,
    plan_speed_weighted,
    select_tail_steal,
)
from robosched.core.types import NodeState


@dataclass
class SimNodeSpec:
    node_id: str
    concurrency: int
    worker_rate_steps_s: float
    drift_at_s: float | None = None
    drift_factor: float = 1.0


def simulate_policy(
    *,
    policy: str,
    items: list[dict[str, Any]],
    true_steps: dict[str, int],
    node_specs: list[SimNodeSpec],
    switch_overhead_s: float = 2.0,
    pilot_episodes_per_task: int = 1,
    pilot_mode: str = "streaming",
    block_size: int = 2,
    min_steal_gain_s: float = 0.5,
) -> dict[str, Any]:
    items_by_id = {it["item_id"]: it for it in items}
    estimator = CostEstimator(prior_switch_overhead_s=switch_overhead_s)
    nodes: dict[str, NodeState] = {}
    spec_by_id = {s.node_id: s for s in node_specs}
    for s in node_specs:
        n = NodeState(
            node_id=s.node_id,
            gpu_device=s.node_id,
            concurrency=s.concurrency,
            replicas=1,
            active_started_ts=0.0,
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

    needs_pilot = pilot_episodes_per_task > 0 and policy not in ("modulo", "central_fifo")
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
        if policy == "modulo":
            for nid, lst in plan_modulo(canonical_ids, sorted(nodes)).items():
                nodes[nid].assigned_backlog = list(lst)
        elif policy == "central_fifo":
            central_queue = list(canonical_ids)

    # Event heap: (finish_t, seq, node_id, worker_id, item_id, elapsed_s, was_switch)
    heap: list[tuple[float, int, str, int, str, float, bool]] = []
    seq = 0
    free_workers: dict[str, list[int]] = {
        s.node_id: list(range(s.concurrency)) for s in node_specs
    }
    worker_group: dict[tuple[str, int], str | None] = {
        (s.node_id, wid): None for s in node_specs for wid in range(s.concurrency)
    }
    steals = 0

    def cur_worker_rate(nid: str, t_s: float) -> float:
        sp = spec_by_id[nid]
        r = sp.worker_rate_steps_s
        if sp.drift_at_s is not None and t_s >= sp.drift_at_s:
            r *= sp.drift_factor
        return max(1.0, r)

    def dispatch_one(nid: str, t_s: float) -> bool:
        nonlocal seq, steals
        if not free_workers[nid]:
            return False
        node = nodes[nid]
        iid: str | None = None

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
                if policy == "cost_aware_rebalance" and node.last_group_id is not None:
                    for idx, cand in enumerate(node.assigned_backlog[:8]):
                        if items_by_id[cand]["group_id"] == node.last_group_id:
                            pick = idx
                            break
                iid = node.assigned_backlog.pop(pick)
            elif policy == "cost_aware_rebalance":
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

        if iid is None:
            return False

        wid = free_workers[nid].pop(0)
        g = items_by_id[iid]["group_id"]
        prev_g = worker_group[(nid, wid)]
        was_sw = prev_g is not None and prev_g != g
        if was_sw:
            node.task_switches += 1
        worker_group[(nid, wid)] = g

        steps = true_steps[iid]
        rate = cur_worker_rate(nid, t_s)
        elapsed_s = (steps / rate) + (switch_overhead_s if was_sw else 0.0)
        node.leased_items[iid] = t_s
        seq += 1
        heapq.heappush(heap, (t_s + elapsed_s, seq, nid, wid, iid, elapsed_s, was_sw))
        return True

    def try_dispatch_all(t_s: float) -> None:
        for nid in sorted(nodes):
            while dispatch_one(nid, t_s):
                pass

    try_dispatch_all(0.0)
    now_s = 0.0
    while heap:
        now_s, _, nid, wid, iid, elapsed_s, was_sw = heapq.heappop(heap)
        node = nodes[nid]
        node.leased_items.pop(iid, None)
        free_workers[nid].append(wid)
        completed.add(iid)
        estimator.observe_completion(
            node,
            group_id=items_by_id[iid]["group_id"],
            work_units=float(true_steps[iid]),
            worker_elapsed_s=elapsed_s,
            now_ts=now_s,
            item_expected_results=1,
            was_task_switch=was_sw,
        )

        if phase == "pilot" and pilot_ids.issubset(completed):
            phase = "main"
            pilot_end_s = now_s
            leased_all = {x for n in nodes.values() for x in n.leased_items}
            rem = [x for x in canonical_ids if x not in completed and x not in leased_all]
            provisional_queue.clear()
            if policy == "speed_weighted":
                for k, lst in plan_speed_weighted(rem, nodes).items():
                    nodes[k].assigned_backlog = list(lst)
            elif policy in ("cost_aware_static", "cost_aware_rebalance"):
                for k, lst in plan_cost_aware_lpt(
                    rem, items_by_id, nodes, estimator, now_ts=now_s, block_size=block_size
                ).items():
                    nodes[k].assigned_backlog = list(lst)
            elif policy == "central_lpt":
                central_queue = sorted(
                    rem,
                    key=lambda x: (-estimator.item_cost_units(items_by_id[x]), x),
                )

        try_dispatch_all(now_s)

    assert len(completed) == len(canonical_ids), "replay missed items"
    makespan_s = max(1e-6, now_s)
    finishes = [n.last_complete_ts or 0.0 for n in nodes.values()]
    idle_pct = sum(makespan_s - f for f in finishes) / (len(finishes) * makespan_s) * 100.0
    imbal = makespan_s / max(1e-6, sum(finishes) / len(finishes))
    return {
        "policy": policy,
        "pilot_mode": pilot_mode,
        "makespan_s": round(makespan_s, 1),
        "pilot_s": round(pilot_end_s, 1),
        "tail_idle_pct": round(idle_pct, 1),
        "imbalance": round(imbal, 3),
        "steals": steals,
        "switches": sum(n.task_switches for n in nodes.values()),
    }


def run_replay_suite(
    *,
    records_path: Path,
    episodes_per_task: int = 50,
    seed: int = 42,
    switch_overhead_s: float = 2.0,
) -> None:
    recs = json.loads(Path(records_path).read_text(encoding="utf-8"))
    by_task: dict[str, list[int]] = {}
    for r in recs:
        by_task.setdefault(str(r["group_id"]), []).append(max(20, int(r["steps"])))
    tasks = sorted(by_task.keys())

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    true_steps: dict[str, int] = {}
    ordinal = 0
    for ep in range(episodes_per_task):
        for gid in tasks:
            iid = f"{gid}-ep-{ep:04d}"
            items.append(
                {
                    "ordinal": ordinal,
                    "item_id": iid,
                    "group_id": gid,
                    "payload": {"task": gid, "ep": ep},
                    "expected_results": 1,
                }
            )
            sample = rng.choice(by_task[gid])
            jitter = int(round(sample * rng.uniform(0.95, 1.05)))
            true_steps[iid] = max(20, min(520, jitter))
            ordinal += 1

    scenarios = [
        (
            "A_4node_homo_gcd_skew (4x K2, gcd(10,4)=2)",
            [SimNodeSpec(f"node{i}", 2, 12.0) for i in range(4)],
        ),
        (
            "B_4node_hetero (K4/K2/K2/K1)",
            [
                SimNodeSpec("node0", 4, 11.5),
                SimNodeSpec("node1", 2, 12.0),
                SimNodeSpec("node2", 2, 11.5),
                SimNodeSpec("node3", 1, 11.5),
            ],
        ),
        (
            "C_4node_hetero_plus_drift (node0 slows 60% at t=120s)",
            [
                SimNodeSpec("node0", 4, 11.5, drift_at_s=120.0, drift_factor=0.4),
                SimNodeSpec("node1", 2, 12.0),
                SimNodeSpec("node2", 2, 11.5),
                SimNodeSpec("node3", 1, 11.5),
            ],
        ),
    ]

    for title, specs in scenarios:
        print(f"\n=== Replay Scenario: {title} ({len(items)} episodes) ===")
        base_mk: float | None = None
        runs_to_test = [
            ("modulo", "blocking"),
            ("speed_weighted", "streaming"),
            ("cost_aware_static", "streaming"),
            ("central_fifo", "blocking"),
            ("cost_aware_rebalance", "blocking"),
            ("cost_aware_rebalance", "streaming"),
        ]
        for pol, pmode in runs_to_test:
            res = simulate_policy(
                policy=pol,
                items=items,
                true_steps=true_steps,
                node_specs=specs,
                switch_overhead_s=switch_overhead_s,
                pilot_mode=pmode,
            )
            if base_mk is None:
                base_mk = res["makespan_s"]
            sp = base_mk / max(1e-6, res["makespan_s"])
            label = f"{pol}({pmode[:3]})" if pol == "cost_aware_rebalance" else pol
            print(
                f"  {label:<26} makespan={res['makespan_s']:7.1f}s ({sp:4.2f}x) "
                f"pilot={res['pilot_s']:5.1f}s idle={res['tail_idle_pct']:5.1f}% "
                f"imbal={res['imbalance']:5.3f}x steals={res['steals']:3d} sw={res['switches']:4d}"
            )
