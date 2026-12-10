"""Allocation, mid-run block rebalancing, ERT-guarded tail stealing, and speculative tail backups."""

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
    "cost_aware_rebalance",
)


def estimate_inflight_remaining_units(
    node: NodeState,
    items_by_id: dict[str, dict[str, Any]],
    estimator: CostEstimator,
    now_ts: float,
    *,
    exclude_item_id: str | None = None,
) -> list[float]:
    """Estimate remaining work units for currently leased (in-flight) items on `node`."""
    rem: list[float] = []
    for iid, lease_ts in node.leased_items.items():
        if iid == exclude_item_id:
            continue
        full_c = estimator.item_cost_units(items_by_id[iid])
        elapsed = max(0.0, now_ts - lease_ts)
        done_est = min(0.8 * full_c, elapsed * max(0.5, node.est_worker_rate))
        rem.append(max(1.0, full_c - done_est))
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
    """Estimated Remaining Time (seconds) for `node` to finish leased + assigned items."""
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
        full_c = estimator.item_cost_units(items_by_id[iid])
        elapsed = max(0.0, now_ts - lease_ts)
        done_est = min(0.8 * full_c, elapsed * max(0.5, node.est_worker_rate))
        rem_costs.append(max(1.0, full_c - done_est))

    for iid in node.assigned_backlog:
        if iid in rem_set:
            continue
        rem_costs.append(estimator.item_cost_units(items_by_id[iid]))

    added_single_s = 0.0
    for iid in add_list:
        add_c = estimator.item_cost_units(items_by_id[iid])
        rem_costs.append(add_c)
        added_single_s = max(
            added_single_s, (add_c / max(0.5, node.est_worker_rate)) + max(0.0, extra_switch_s)
        )

    if not rem_costs:
        return 0.0

    total_units = sum(rem_costs)
    max_single = max(rem_costs)
    pool_t = (total_units / max(0.5, node.est_pool_rate)) + (
        max(0.0, extra_switch_s) / node.effective_concurrency()
    )
    single_t = max(max_single / max(0.5, node.est_worker_rate), added_single_s)
    return max(pool_t, single_t)


def plan_modulo(
    item_ids: list[str],
    node_ids: list[str],
) -> dict[str, list[str]]:
    """Exact replica of RoboScope Kit native `position % N == shard_index`."""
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


def order_node_backlog(
    item_ids: list[str],
    items_by_id: dict[str, dict[str, Any]],
    estimator: CostEstimator,
) -> list[str]:
    """Order a node's local backlog by risk-adjusted LPT keeping same-task items contiguous."""
    g_buckets: dict[str, list[str]] = defaultdict(list)
    for iid in item_ids:
        g_buckets[items_by_id[iid]["group_id"]].append(iid)
    ordered: list[str] = []
    for g in sorted(g_buckets, key=lambda g: (-estimator.task_priority_score(g), g)):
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
) -> dict[str, list[str]]:
    """Heterogeneous Min-EFT + risk-adjusted LPT allocation with task-locality grouping."""
    alive_ids = sorted(nid for nid, n in nodes.items() if n.is_schedulable())
    assignment: dict[str, list[str]] = {nid: [] for nid in alive_ids}
    if not alive_ids or not item_ids:
        return assignment

    eff_block = estimator.recommended_block_size(block_size)

    by_group: dict[str, list[str]] = defaultdict(list)
    for iid in item_ids:
        by_group[items_by_id[iid]["group_id"]].append(iid)

    # Risk-adjusted LPT ordering: high-mean AND high-variance (bimodal timeout) tasks first!
    ordered_groups = sorted(
        by_group.keys(),
        key=lambda g: (-estimator.task_priority_score(g), g),
    )

    blocks: list[tuple[str, float, list[str]]] = []
    for g in ordered_groups:
        g_items = by_group[g]
        for idx in range(0, len(g_items), max(1, eff_block)):
            chunk = g_items[idx : idx + max(1, eff_block)]
            cost = sum(estimator.item_cost_units(items_by_id[iid]) for iid in chunk)
            blocks.append((g, cost, chunk))

    load_units: dict[str, float] = {}
    node_groups: dict[str, set[str]] = {}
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

    eff_sw = estimator.effective_switch_overhead_s()
    for g, cost, chunk in blocks:
        efts: dict[str, float] = {}
        for nid in alive_ids:
            rate = max(0.5, nodes[nid].est_pool_rate)
            sw_s = 0.0 if g in node_groups[nid] else (
                eff_sw / nodes[nid].effective_concurrency()
            )
            efts[nid] = (load_units[nid] + cost) / rate + sw_s

        min_eft = min(efts.values())
        locality_cands = [
            nid
            for nid in alive_ids
            if g in node_groups[nid] and efts[nid] <= min_eft * (1.0 + locality_tie_margin)
        ]
        if locality_cands:
            chosen = min(locality_cands, key=lambda nid: (efts[nid], nid))
        else:
            chosen = min(alive_ids, key=lambda nid: (efts[nid], nid))

        assignment[chosen].extend(chunk)
        load_units[chosen] += cost
        node_groups[chosen].add(g)

    for nid in alive_ids:
        assignment[nid] = order_node_backlog(assignment[nid], items_by_id, estimator)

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
) -> list[dict[str, Any]]:
    """Proactively transfer contiguous same-task blocks between unstarted backlogs mid-run.

    Fixes cold-start rate calibration errors and mid-run node slowdowns BEFORE fast nodes
    drain to zero, preserving MuJoCo task locality better than late single-item stealing.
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

        # Build contiguous same-group candidate blocks from the tail of donor's backlog.
        group_tails: dict[str, list[str]] = defaultdict(list)
        for iid in reversed(donor.assigned_backlog):
            g = items_by_id[iid]["group_id"]
            if len(group_tails[g]) < max_block_size:
                group_tails[g].append(iid)

        best: tuple[float, str, list[str]] | None = None
        cur_pair_max = max(donor_ert, recv_ert)
        recv_groups = set(recv.recent_groups) | {
            items_by_id[x]["group_id"] for x in recv.assigned_backlog
        }
        if recv.last_group_id:
            recv_groups.add(recv.last_group_id)

        for g, tail_ids in group_tails.items():
            # Try block sizes from largest contiguous chunk down to 1.
            for bsz in range(len(tail_ids), 0, -1):
                blk = tail_ids[:bsz]
                is_local = g in recv_groups
                extra_sw = 0.0 if is_local else eff_sw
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
                    # Reward moving multi-item local blocks slightly for reduced switching.
                    score = gain + (0.6 if is_local else 0.0) + 0.15 * len(blk)
                    if best is None or score > best[0]:
                        best = (score, g, blk)

        if best is None:
            break

        _, chosen_g, chosen_blk = best
        blk_set = set(chosen_blk)
        donor.assigned_backlog = [x for x in donor.assigned_backlog if x not in blk_set]
        recv.assigned_backlog.extend(chosen_blk)
        recv.assigned_backlog = order_node_backlog(recv.assigned_backlog, items_by_id, estimator)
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


def select_tail_steal(
    thief_id: str,
    nodes: dict[str, NodeState],
    items_by_id: dict[str, dict[str, Any]],
    estimator: CostEstimator,
    now_ts: float,
    *,
    min_gain_s: float = 0.5,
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

    cur_thief_ert = estimate_node_ert_s(thief, items_by_id, estimator, now_ts)
    mean_ep = estimator.mean_episode_elapsed_s()
    eff_min_gain = min(min_gain_s, 0.20 * mean_ep) if mean_ep > 0.0 else min_gain_s
    eff_sw = estimator.effective_switch_overhead_s()

    for victim_ert, victim_id in victims:
        victim = nodes[victim_id]
        cur_pair_max = max(cur_thief_ert, victim_ert)
        if cur_thief_ert >= victim_ert - eff_min_gain:
            continue

        seen_groups: set[str] = set()
        candidates: list[str] = []
        for iid in reversed(victim.assigned_backlog):
            g = items_by_id[iid]["group_id"]
            if g not in seen_groups:
                seen_groups.add(g)
                candidates.append(iid)

        best_choice: tuple[float, int, str] | None = None
        for iid in candidates:
            g = items_by_id[iid]["group_id"]
            is_local = g == thief.last_group_id or g in thief.recent_groups
            extra_sw = 0.0 if is_local else eff_sw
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
) -> tuple[str, str] | None:
    """When zero unstarted items remain, speculatively duplicate a lagging straggler item.

    Only triggers if `idle_node_id` can execute the item from scratch strictly faster than
    the lagging node's estimated remaining time (or the item has run > 1.5x expected duration),
    and at most one backup copy per item is ever launched.
    """
    helper = nodes[idle_node_id]
    if not helper.is_schedulable():
        return None
    # Never speculate while unstarted items exist anywhere.
    if any(n.assigned_backlog for n in nodes.values() if n.status != NodeStatus.DEAD):
        return None

    mean_ep = estimator.mean_episode_elapsed_s()
    eff_min_gain = min(min_gain_s, 0.35 * mean_ep) if mean_ep > 0.0 else min_gain_s
    eff_sw = estimator.effective_switch_overhead_s()

    best: tuple[float, str, str] | None = None
    for owner_id, owner in nodes.items():
        if owner_id == idle_node_id or owner.status == NodeStatus.DEAD:
            continue
        for iid, lease_ts in owner.leased_items.items():
            if iid in already_speculated or iid in helper.leased_items:
                continue
            full_c = estimator.item_cost_units(items_by_id[iid])
            owner_rate = max(0.5, owner.est_worker_rate)
            expected_owner_s = full_c / owner_rate
            elapsed_s = max(0.0, now_ts - lease_ts)
            # If an item already overran expected duration, it may be hitting a timeout or slowdown;
            # assume remaining time is at least 0.5 * expected_owner_s when stalled.
            if elapsed_s > 1.35 * expected_owner_s:
                est_owner_rem_s = max(0.5 * expected_owner_s, expected_owner_s * 0.65)
            else:
                est_owner_rem_s = max(0.0, expected_owner_s - elapsed_s)

            g = items_by_id[iid]["group_id"]
            is_local = g == helper.last_group_id or g in helper.recent_groups
            helper_full_s = (full_c / max(0.5, helper.est_worker_rate)) + (
                0.0 if is_local else eff_sw
            )
            gain = est_owner_rem_s - helper_full_s
            if gain >= eff_min_gain:
                if best is None or gain > best[0]:
                    best = (gain, owner_id, iid)

    if best is None:
        return None
    return best[1], best[2]
