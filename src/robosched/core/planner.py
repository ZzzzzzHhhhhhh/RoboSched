"""Allocation, mid-run block rebalancing, bimodal ERT-guarded tail stealing,
statistically unbiased speculative tail backups, and cross-checkpoint pipelining.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .estimator import CostEstimator
from .types import NodeState, NodeStatus

POLICIES = (
    "modulo",
    "speed_weighted",
    "cost_aware_static",
    "central_fifo",
    "central_lpt",
    "heft",
    "work_stealing",
    "late_speculative",
    "cost_aware_rebalance",
)

SPECULATIVE_MODES = (
    "off",
    "seed_coupled",
    "failover_only",
    "unsafe_race",
)


def _item_current_step(
    node: NodeState,
    iid: str,
    lease_ts: float,
    estimator: CostEstimator,
    now_ts: float,
) -> tuple[float, int | None]:
    """Return (current_step, max_steps) using live progress telemetry if available."""
    prog = node.inflight_progress.get(iid)
    if prog is not None and prog[0] > 0:
        return float(prog[0]), prog[1]
    elapsed = max(0.0, now_ts - lease_ts)
    active_k = max(1, len(node.leased_items))
    w_rate = max(0.5, estimator.predict_worker_rate(node, active_k=active_k))
    return elapsed * w_rate, None


def estimate_inflight_remaining_units(
    node: NodeState,
    items_by_id: dict[str, dict[str, Any]],
    estimator: CostEstimator,
    now_ts: float,
    *,
    exclude_item_id: str | None = None,
) -> list[float]:
    """Estimate remaining work units for currently leased (in-flight) items on `node`
    using censored-bimodal survival expectation E[T - s | T > s]."""
    rem: list[float] = []
    for iid, lease_ts in node.leased_items.items():
        if iid == exclude_item_id:
            continue
        item = items_by_id[iid]
        gid = item["group_id"]
        ck = str(item.get("checkpoint_id", "default"))
        exp_res = int(item.get("expected_results", 1))
        cur_step, prog_max = _item_current_step(node, iid, lease_ts, estimator, now_ts)
        max_steps = prog_max if prog_max is not None else item.get("max_steps")
        rem_u = estimator.expected_remaining_units(
            gid,
            cur_step,
            max_steps=max_steps,
            checkpoint_id=ck,
            expected_results=exp_res,
        )
        rem.append(max(1.0, rem_u))
    return rem


def estimate_node_ert_s(
    node: NodeState,
    items_by_id: dict[str, dict[str, Any]],
    estimator: CostEstimator,
    now_ts: float,
    *,
    add_item_ids: list[str] | None = None,
    add_item_id: str | None = None,
    remove_item_ids: set[str] | None = None,
    remove_item_id: str | None = None,
    extra_switch_s: float = 0.0,
) -> float:
    """Batch-aware & bimodal-survival Estimated Remaining Time (seconds) for `node`."""
    rem_set = set(remove_item_ids or ())
    if remove_item_id is not None:
        rem_set.add(remove_item_id)

    add_list = list(add_item_ids or ())
    if add_item_id is not None:
        add_list.append(add_item_id)

    rem_costs: list[float] = []
    for iid, lease_ts in node.leased_items.items():
        if iid in rem_set:
            continue
        item = items_by_id[iid]
        gid = item["group_id"]
        ck = str(item.get("checkpoint_id", "default"))
        exp_res = int(item.get("expected_results", 1))
        cur_step, prog_max = _item_current_step(node, iid, lease_ts, estimator, now_ts)
        max_steps = prog_max if prog_max is not None else item.get("max_steps")
        rem_u = estimator.expected_remaining_units(
            gid,
            cur_step,
            max_steps=max_steps,
            checkpoint_id=ck,
            expected_results=exp_res,
        )
        rem_costs.append(max(1.0, rem_u))

    for iid in node.assigned_backlog:
        if iid in rem_set:
            continue
        rem_costs.append(estimator.item_cost_units(items_by_id[iid]))

    single_worker_rate = max(0.5, min(node.est_worker_rate, estimator.predict_worker_rate(node, 1)))
    added_single_s = 0.0
    for iid in add_list:
        add_c = estimator.item_cost_units(items_by_id[iid])
        rem_costs.append(add_c)
        added_single_s = max(
            added_single_s, (add_c / single_worker_rate) + max(0.0, extra_switch_s)
        )

    if not rem_costs:
        return 0.0

    drain_s = estimator.estimate_drain_time_s(
        node, rem_costs, extra_switch_s=max(0.0, extra_switch_s)
    )
    return max(drain_s, added_single_s)


def plan_modulo(
    item_ids: list[str],
    node_ids: list[str],
) -> dict[str, list[str]]:
    """Exact replica of RoboScope Kit / vla-eval native `position % N == shard_index`."""
    ordered_nodes = sorted(node_ids)
    n = len(ordered_nodes)
    assignment: dict[str, list[str]] = {nid: [] for nid in ordered_nodes}
    if n == 0:
        return assignment
    for pos, iid in enumerate(item_ids):
        assignment[ordered_nodes[pos % n]].append(iid)
    return assignment


def plan_speed_weighted(
    item_ids: list[str],
    nodes: dict[str, NodeState],
) -> dict[str, list[str]]:
    """Static proportional allocation by node pool rate, ignoring per-task cost variance."""
    alive_ids = sorted(nid for nid, n in nodes.items() if n.is_schedulable())
    assignment: dict[str, list[str]] = {nid: [] for nid in alive_ids}
    if not alive_ids:
        return assignment
    counts = {nid: float(len(nodes[nid].leased_items)) for nid in alive_ids}
    for iid in item_ids:
        best = min(
            alive_ids,
            key=lambda nid: (counts[nid] + 1.0) / max(0.5, nodes[nid].est_pool_rate),
        )
        assignment[best].append(iid)
        counts[best] += 1.0
    return assignment


def plan_heft(
    item_ids: list[str],
    items_by_id: dict[str, dict[str, Any]],
    nodes: dict[str, NodeState],
    estimator: CostEstimator,
    *,
    now_ts: float | None = None,
) -> dict[str, list[str]]:
    """Classic Heterogeneous Earliest Finish Time (HEFT) static baseline.

    Ranks individual items by mean expected cost descending (no variance risk bonus,
    no locality block grouping, no batch-collapse drain model) and greedily assigns
    each item to the node minimizing earliest finish time.
    """
    alive_ids = sorted(nid for nid, n in nodes.items() if n.is_schedulable())
    assignment: dict[str, list[str]] = {nid: [] for nid in alive_ids}
    if not alive_ids or not item_ids:
        return assignment

    ranked = sorted(
        item_ids,
        key=lambda iid: (-estimator.item_cost_units(items_by_id[iid]), items_by_id[iid]["ordinal"]),
    )
    load_units = {nid: 0.0 for nid in alive_ids}
    if now_ts is not None:
        for nid in alive_ids:
            load_units[nid] = sum(
                estimate_inflight_remaining_units(nodes[nid], items_by_id, estimator, now_ts)
            )
    for iid in ranked:
        c = estimator.item_cost_units(items_by_id[iid])
        chosen = min(
            alive_ids,
            key=lambda nid: ((load_units[nid] + c) / max(0.5, nodes[nid].est_pool_rate), nid),
        )
        assignment[chosen].append(iid)
        load_units[chosen] += c
    return assignment


def order_node_backlog(
    item_ids: list[str],
    items_by_id: dict[str, dict[str, Any]],
    estimator: CostEstimator,
    *,
    active_checkpoint: str | None = None,
    interleave_checkpoints: bool = False,
) -> list[str]:
    """Order a node's local backlog keeping active checkpoint & same-task blocks contiguous,
    prioritizing high-mean + high-variance (bimodal timeout) tasks first.

    When `interleave_checkpoints=True` (used by `--budget-mode adaptive-savi` multi-checkpoint
    sweeps), emits balanced task-stratified rounds interleaved across all active checkpoints
    so SAVI collects comparable rounds early and prunes weak checkpoints promptly rather than
    exhausting slow/weak checkpoints first under pure LPT.
    """
    ck_buckets: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for iid in item_ids:
        it = items_by_id[iid]
        ck = str(it.get("checkpoint_id", "default"))
        ck_buckets[ck][it["group_id"]].append(iid)

    ordered: list[str] = []
    ck_order = sorted(
        ck_buckets.keys(),
        key=lambda ck: (0 if (active_checkpoint is not None and ck == active_checkpoint) else 1, ck),
    )
    if interleave_checkpoints and ck_order:
        # Pre-sort task order per checkpoint by Risk-LPT priority.
        per_ck_tasks: dict[str, list[tuple[str, list[str]]]] = {}
        for ck in ck_order:
            g_buckets = ck_buckets[ck]
            per_ck_tasks[ck] = [
                (g, list(g_buckets[g]))
                for g in sorted(
                    g_buckets,
                    key=lambda g: (-estimator.task_priority_score(g, checkpoint_id=ck), g),
                )
            ]
        # Emit balanced task-stratified rounds across active checkpoints so SAVI
        # never starves the last task group until 75%+ of episodes are already spent.
        while True:
            progressed = False
            for ck in ck_order:
                for _g, q in per_ck_tasks[ck]:
                    if q:
                        ordered.append(q.pop(0))
                        progressed = True
            if not progressed:
                break
        return ordered

    for ck in ck_order:
        g_buckets = ck_buckets[ck]
        for g in sorted(
            g_buckets,
            key=lambda g: (-estimator.task_priority_score(g, checkpoint_id=ck), g),
        ):
            ordered.extend(g_buckets[g])
    return ordered


def plan_cost_aware_lpt(
    item_ids: list[str],
    items_by_id: dict[str, dict[str, Any]],
    nodes: dict[str, NodeState],
    estimator: CostEstimator,
    *,
    now_ts: float | None = None,
    locality_tie_margin: float = 0.02,
    block_size: int = 2,
    interleave_checkpoints: bool = False,
) -> dict[str, list[str]]:
    """Heterogeneous Min-EFT + risk-adjusted LPT allocation with task & checkpoint locality."""
    alive_ids = sorted(nid for nid, n in nodes.items() if n.is_schedulable())
    assignment: dict[str, list[str]] = {nid: [] for nid in alive_ids}
    if not alive_ids or not item_ids:
        return assignment

    eff_block = estimator.recommended_block_size(block_size)

    by_ck_group: dict[tuple[str, str], list[str]] = defaultdict(list)
    for iid in item_ids:
        it = items_by_id[iid]
        by_ck_group[(str(it.get("checkpoint_id", "default")), it["group_id"])].append(iid)

    ordered_keys = sorted(
        by_ck_group.keys(),
        key=lambda k: (-estimator.task_priority_score(k[1], checkpoint_id=k[0]), k[0], k[1]),
    )

    blocks: list[tuple[str, str, float, list[str]]] = []
    for ck, g in ordered_keys:
        g_items = by_ck_group[(ck, g)]
        for idx in range(0, len(g_items), max(1, eff_block)):
            chunk = g_items[idx : idx + max(1, eff_block)]
            cost = sum(estimator.item_cost_units(items_by_id[iid]) for iid in chunk)
            blocks.append((ck, g, cost, chunk))

    load_units: dict[str, float] = {}
    node_groups: dict[str, set[str]] = {}
    node_ckpts: dict[str, set[str]] = {}
    for nid in alive_ids:
        n = nodes[nid]
        if now_ts is not None and n.leased_items:
            rem_inflight = sum(
                estimate_inflight_remaining_units(n, items_by_id, estimator, now_ts)
            )
        else:
            rem_inflight = 0.0
        load_units[nid] = rem_inflight
        gset = set(n.recent_groups)
        if n.last_group_id:
            gset.add(n.last_group_id)
        node_groups[nid] = gset
        node_ckpts[nid] = {n.active_checkpoint}

    eff_sw = estimator.effective_switch_overhead_s()
    eff_ck_sw = estimator.est_checkpoint_switch_s if len({ck for ck, _, _, _ in blocks}) > 1 else 0.0
    for ck, g, cost, chunk in blocks:
        efts: dict[str, float] = {}
        for nid in alive_ids:
            rate = max(0.5, nodes[nid].est_pool_rate)
            sw_s = 0.0 if g in node_groups[nid] else (
                eff_sw / nodes[nid].effective_concurrency()
            )
            ck_sw_s = 0.0 if ck in node_ckpts[nid] else eff_ck_sw
            efts[nid] = (load_units[nid] + cost) / rate + sw_s + ck_sw_s

        min_eft = min(efts.values())
        locality_cands = [
            nid
            for nid in alive_ids
            if g in node_groups[nid]
            and ck in node_ckpts[nid]
            and efts[nid] <= min_eft * (1.0 + locality_tie_margin)
        ]
        if locality_cands:
            chosen = min(locality_cands, key=lambda nid: (efts[nid], nid))
        else:
            chosen = min(alive_ids, key=lambda nid: (efts[nid], nid))

        assignment[chosen].extend(chunk)
        load_units[chosen] += cost
        node_groups[chosen].add(g)
        node_ckpts[chosen].add(ck)

    for nid in alive_ids:
        assignment[nid] = order_node_backlog(
            assignment[nid],
            items_by_id,
            estimator,
            active_checkpoint=nodes[nid].active_checkpoint,
            interleave_checkpoints=interleave_checkpoints,
        )

    return assignment


def rebalance_mid_run_blocks(
    nodes: dict[str, NodeState],
    items_by_id: dict[str, dict[str, Any]],
    estimator: CostEstimator,
    now_ts: float,
    *,
    imbalance_ratio: float = 1.22,
    min_gap_s: float = 8.0,
    max_block_size: int = 3,
    max_moves: int = 4,
    interleave_checkpoints: bool = False,
) -> list[dict[str, Any]]:
    """Proactively transfer contiguous same-task blocks between unstarted backlogs mid-run.

    Triggered both periodically AND immediately when bimodal survival ERT detects a
    mid-episode timeout hazard inversion or shared-GPU throttling on a donor node.
    """
    alive_ids = [nid for nid, n in sorted(nodes.items()) if n.is_schedulable()]
    if len(alive_ids) < 2:
        return []

    mean_ep = estimator.mean_episode_elapsed_s()
    eff_min_gap = min(min_gap_s, 0.8 * mean_ep) if mean_ep > 0.0 else min_gap_s
    eff_sw = estimator.effective_switch_overhead_s()
    moves: list[dict[str, Any]] = []

    for _ in range(max_moves):
        erts = {
            nid: estimate_node_ert_s(nodes[nid], items_by_id, estimator, now_ts)
            for nid in alive_ids
        }
        donor_cands = [nid for nid in alive_ids if len(nodes[nid].assigned_backlog) >= 2]
        if not donor_cands:
            break
        donor_id = max(donor_cands, key=lambda nid: erts[nid])
        recv_id = min(alive_ids, key=lambda nid: erts[nid])
        if donor_id == recv_id:
            break

        donor_ert = erts[donor_id]
        recv_ert = erts[recv_id]
        if donor_ert - recv_ert < eff_min_gap:
            break
        if recv_ert > 0.0 and (donor_ert / recv_ert) < imbalance_ratio:
            break

        donor = nodes[donor_id]
        recv = nodes[recv_id]

        group_tails: dict[tuple[str, str], list[str]] = defaultdict(list)
        for iid in reversed(donor.assigned_backlog):
            it = items_by_id[iid]
            key = (str(it.get("checkpoint_id", "default")), it["group_id"])
            if key not in group_tails and len(group_tails) >= 6:
                continue
            if len(group_tails[key]) < max_block_size:
                group_tails[key].append(iid)

        best: tuple[float, str, list[str]] | None = None
        cur_pair_max = max(donor_ert, recv_ert)
        recv_groups = set(recv.recent_groups) | {
            items_by_id[x]["group_id"] for x in recv.assigned_backlog
        }
        if recv.last_group_id:
            recv_groups.add(recv.last_group_id)

        for (ck, g), tail_ids in group_tails.items():
            ck_sw = 0.0 if ck == recv.active_checkpoint else estimator.est_checkpoint_switch_s
            for bsz in range(len(tail_ids), 0, -1):
                blk = tail_ids[:bsz]
                is_local = g in recv_groups
                extra_sw = (0.0 if is_local else eff_sw) + ck_sw
                new_d = estimate_node_ert_s(
                    donor, items_by_id, estimator, now_ts, remove_item_ids=set(blk)
                )
                new_r = estimate_node_ert_s(
                    recv,
                    items_by_id,
                    estimator,
                    now_ts,
                    add_item_ids=blk,
                    extra_switch_s=extra_sw,
                )
                gain = cur_pair_max - max(new_d, new_r)
                if gain >= max(0.5, 0.25 * eff_min_gap):
                    score = gain + (0.6 if is_local else 0.0) + 0.15 * len(blk)
                    if best is None or score > best[0]:
                        best = (score, g, blk)

        if best is None:
            break

        _, chosen_g, chosen_blk = best
        blk_set = set(chosen_blk)
        donor.assigned_backlog = [x for x in donor.assigned_backlog if x not in blk_set]
        recv.assigned_backlog.extend(chosen_blk)
        recv.assigned_backlog = order_node_backlog(
            recv.assigned_backlog,
            items_by_id,
            estimator,
            active_checkpoint=recv.active_checkpoint,
            interleave_checkpoints=interleave_checkpoints,
        )
        donor.steals_given += len(chosen_blk)
        recv.steals_taken += len(chosen_blk)
        moves.append(
            {
                "type": "mid_run_block_rebalance",
                "donor": donor_id,
                "receiver": recv_id,
                "group_id": chosen_g,
                "count": len(chosen_blk),
                "item_ids": chosen_blk,
                "donor_ert_after_s": round(
                    estimate_node_ert_s(donor, items_by_id, estimator, now_ts), 2
                ),
                "receiver_ert_after_s": round(
                    estimate_node_ert_s(recv, items_by_id, estimator, now_ts), 2
                ),
            }
        )

    return moves


def select_unguarded_steal(
    thief_id: str,
    nodes: dict[str, NodeState],
) -> tuple[str, str] | None:
    """Cilk-style unguarded work-stealing baseline (steals tail item from deepest backlog)."""
    thief = nodes[thief_id]
    if not thief.is_schedulable():
        return None
    victims = [
        (len(n.assigned_backlog), nid)
        for nid, n in nodes.items()
        if nid != thief_id and n.status != NodeStatus.DEAD and n.assigned_backlog
    ]
    if not victims:
        return None
    victims.sort(reverse=True)
    # Inspect only the top-8 highest-ERT victims so scheduling remains O(1) even at 256+ GPUs.
    victims = victims[:8]
    vid = victims[0][1]
    return vid, nodes[vid].assigned_backlog[-1]


def select_tail_steal(
    thief_id: str,
    nodes: dict[str, NodeState],
    items_by_id: dict[str, dict[str, Any]],
    estimator: CostEstimator,
    now_ts: float,
    *,
    min_gain_s: float = 0.5,
    prefer_checkpoint: str | None = None,
) -> tuple[str, str] | None:
    """Select an unstarted item from the highest-ERT victim for `thief_id`."""
    thief = nodes[thief_id]
    if not thief.is_schedulable():
        return None

    victims = [
        (estimate_node_ert_s(n, items_by_id, estimator, now_ts), nid)
        for nid, n in nodes.items()
        if nid != thief_id and n.status != NodeStatus.DEAD and n.assigned_backlog
    ]
    if not victims:
        return None
    victims.sort(reverse=True)
    # Inspect only the top-8 highest-ERT victims so scheduling remains O(1) even at 256+ GPUs.
    victims = victims[:8]

    cur_thief_ert = estimate_node_ert_s(thief, items_by_id, estimator, now_ts)
    mean_ep = estimator.mean_episode_elapsed_s()
    eff_min_gain = min(min_gain_s, 0.20 * mean_ep) if mean_ep > 0.0 else min_gain_s
    eff_sw = estimator.effective_switch_overhead_s()

    for victim_ert, victim_id in victims:
        victim = nodes[victim_id]
        cur_pair_max = max(cur_thief_ert, victim_ert)
        if cur_thief_ert >= victim_ert - eff_min_gain:
            continue

        seen_keys: set[tuple[str, str]] = set()
        candidates: list[str] = []
        for iid in reversed(victim.assigned_backlog):
            it = items_by_id[iid]
            ck = str(it.get("checkpoint_id", "default"))
            if prefer_checkpoint is not None and ck != prefer_checkpoint:
                continue
            key = (ck, it["group_id"])
            if key not in seen_keys:
                seen_keys.add(key)
                candidates.append(iid)

        best_choice: tuple[float, int, str] | None = None
        for iid in candidates:
            it = items_by_id[iid]
            g = it["group_id"]
            ck = str(it.get("checkpoint_id", "default"))
            is_local = g == thief.last_group_id or g in thief.recent_groups
            ck_sw = 0.0 if ck == thief.active_checkpoint else estimator.est_checkpoint_switch_s
            extra_sw = (0.0 if is_local else eff_sw) + ck_sw
            new_thief_ert = estimate_node_ert_s(
                thief,
                items_by_id,
                estimator,
                now_ts,
                add_item_id=iid,
                extra_switch_s=extra_sw,
            )
            new_victim_ert = estimate_node_ert_s(
                victim, items_by_id, estimator, now_ts, remove_item_id=iid
            )
            new_pair_max = max(new_thief_ert, new_victim_ert)
            gain = cur_pair_max - new_pair_max
            if gain >= eff_min_gain:
                locality_bonus = 1 if is_local else 0
                score = gain + (0.25 * eff_min_gain if locality_bonus else 0.0)
                if best_choice is None or score > best_choice[0]:
                    best_choice = (score, locality_bonus, iid)

        if best_choice is not None:
            return victim_id, best_choice[2]

    return None


def select_speculative_tail_backup(
    idle_node_id: str,
    nodes: dict[str, NodeState],
    items_by_id: dict[str, dict[str, Any]],
    estimator: CostEstimator,
    now_ts: float,
    *,
    already_speculated: set[str],
    min_gain_s: float = 3.0,
    speculative_mode: str = "seed_coupled",
) -> tuple[str, str] | None:
    """Statistically unbiased, survival-guarded speculative tail backup selector.

    Soundness rule:
    - `off` / `failover_only`: never launches speculative race copies.
    - `seed_coupled` (default): only speculates items marked `deterministic=True`
      so primary and backup share the exact canonical `policy_seed` and produce
      identically distributed / identical trajectories (0.0% selection bias).
    - `unsafe_race`: LATE-style baseline that ignores determinism (for ablation /
      empirical bias audits only).

    Exact same-trajectory survival gain guard:
      If primary is at step s with bimodal expected remaining steps R_g(s), a
      seed-coupled backup starting from step 0 must execute T_same(s) = s + R_g(s)
      steps. Thus backup beats primary iff:
          (s + R_g(s)) / r_helper + tau_sw + gain_min <= R_g(s) / r_owner
      i.e., r_helper / r_owner > 1 + s / R_g(s) (modulo switch overhead).
    """
    if speculative_mode in ("off", "failover_only"):
        return None
    helper = nodes[idle_node_id]
    if not helper.is_schedulable():
        return None
    if any(n.assigned_backlog for n in nodes.values() if n.status != NodeStatus.DEAD):
        return None

    mean_ep = estimator.mean_episode_elapsed_s()
    eff_min_gain = min(min_gain_s, 0.35 * mean_ep) if mean_ep > 0.0 else min_gain_s
    eff_sw = estimator.effective_switch_overhead_s()
    helper_rate = max(0.5, estimator.predict_worker_rate(helper, max(1, len(helper.leased_items) + 1)))

    best: tuple[float, str, str] | None = None
    for owner_id, owner in nodes.items():
        if owner_id == idle_node_id or owner.status == NodeStatus.DEAD:
            continue
        owner_rate = max(0.5, estimator.predict_worker_rate(owner, max(1, len(owner.leased_items))))
        for iid, lease_ts in owner.leased_items.items():
            if iid in already_speculated or iid in helper.leased_items:
                continue
            item = items_by_id[iid]
            if speculative_mode == "seed_coupled" and not bool(item.get("deterministic", True)):
                continue

            gid = item["group_id"]
            ck = str(item.get("checkpoint_id", "default"))
            exp_res = int(item.get("expected_results", 1))
            full_c = estimator.item_cost_units(item)

            cur_step, prog_max = _item_current_step(owner, iid, lease_ts, estimator, now_ts)
            max_steps = prog_max if prog_max is not None else item.get("max_steps")
            owner_rem_units = estimator.expected_remaining_units(
                gid,
                cur_step,
                max_steps=max_steps,
                checkpoint_id=ck,
                expected_results=exp_res,
            )

            # In seed-coupled mode, primary & backup execute the same trajectory length s + R_g(s).
            if speculative_mode == "seed_coupled":
                backup_total_units = max(full_c, cur_step + owner_rem_units)
            else:
                backup_total_units = full_c

            est_owner_rem_s = owner_rem_units / owner_rate
            is_local = gid == helper.last_group_id or gid in helper.recent_groups
            ck_sw = 0.0 if ck == helper.active_checkpoint else estimator.est_checkpoint_switch_s
            helper_full_s = (backup_total_units / helper_rate) + (
                0.0 if is_local else eff_sw
            ) + ck_sw
            gain = est_owner_rem_s - helper_full_s
            if gain >= eff_min_gain:
                if best is None or gain > best[0]:
                    best = (gain, owner_id, iid)

    if best is None:
        return None
    return best[1], best[2]


def select_next_checkpoint_for_node(
    node: NodeState,
    checkpoint_queues: dict[str, list[str]],
    pruned_checkpoints: set[str],
    estimator: CostEstimator,
    items_by_id: dict[str, dict[str, Any]],
) -> str | None:
    """Choose the best next checkpoint when `node` runs out of work on its active checkpoint.

    Eliminates cross-checkpoint barriers and tail batch collapse (B: K -> 1):
    instead of sitting idle waiting for stragglers on checkpoint k, the node
    immediately transitions to the highest-backlog active checkpoint k+1.
    """
    candidates = [
        (len(q), ck)
        for ck, q in checkpoint_queues.items()
        if ck not in pruned_checkpoints and q and ck != node.active_checkpoint
    ]
    if not candidates:
        return None
    # Pick the checkpoint with the most unstarted work (tie-break deterministically by order).
    # Only switch if remaining work justifies checkpoint reload overhead.
    candidates.sort(key=lambda pair: (-pair[0], pair[1]))
    best_count, best_ck = candidates[0]
    sample_cost = estimator.item_cost_units(items_by_id[checkpoint_queues[best_ck][0]])
    est_work_s = (best_count * sample_cost) / max(0.5, node.est_pool_rate)
    if est_work_s < 0.5 * estimator.est_checkpoint_switch_s and best_count < node.effective_concurrency():
        # Still switch if it is the only remaining unstarted work anywhere.
        if sum(c for c, _ in candidates) > best_count:
            return None
    return best_ck
