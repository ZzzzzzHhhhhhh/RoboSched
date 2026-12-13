"""Allocation, mid-run block rebalancing, bimodal ERT-guarded tail stealing,
conditional speculative tail backups, and cross-checkpoint pipelining.
"""

from __future__ import annotations

import math
from bisect import bisect_left, insort
from collections import defaultdict, deque
from typing import Any

from .estimator import CostEstimator
from .types import NodeState, NodeStatus

POLICIES = (
    "modulo",
    "speed_weighted",
    "cost_aware_static",
    "central_fifo",
    "worker_affinity",
    "failure_first",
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


class _DrainSnapshot:
    """Compare unstarted transfers against a single fixed set of costs and leases.

    At most D deletions can bring the (K+D)-th smallest item into the K-item
    tail. All remaining work contributes only its sum at full concurrency.
    Rebuild after a move or any progress/rate change. Never cache across RPCs.
    """

    def __init__(self, node, items, estimator, now_ts, limit):
        self.node = node
        self.items = items
        self.estimator = estimator
        self.now_ts = now_ts
        self.k = node.effective_concurrency()
        self.limit = limit
        costs = estimate_inflight_remaining_units(node, items, estimator, now_ts)
        costs.extend(estimator.item_cost_units(items[i]) for i in node.assigned_backlog)
        # The existing scalar fallback has a different rule for sub-unit costs.
        self.fallback = any(c < 1.0 or not math.isfinite(c) for c in costs)
        costs.sort()
        self.prefix = costs[: self.k + limit]
        self.bulk = math.fsum(costs[self.k + limit:]) if not self.fallback else 0.0

    def score(self, *, remove=(), add=(), switch=0.0):
        if len(remove) > self.limit:
            raise ValueError("transfer exceeds prepared deletion limit")
        est, node = self.estimator, self.node
        def direct():
            return estimate_node_ert_s(node, self.items, est, self.now_ts,
                                       remove_item_ids=set(remove), add_item_ids=list(add),
                                       extra_switch_s=switch)
        if self.fallback:
            return direct()
        tail = self.prefix.copy()
        removed_bulk = []
        for iid in remove:
            cost = est.item_cost_units(self.items[iid])
            pos = bisect_left(tail, cost)
            if pos < len(tail) and tail[pos] == cost:
                tail.pop(pos)
            else:
                removed_bulk.append(cost)
        # Avoid cancellation if the removed work dominates the entire bulk.
        if removed_bulk and math.fsum(removed_bulk) > self.bulk / 2:
            return direct()
        largest = 0.0
        for iid in add:
            cost = est.item_cost_units(self.items[iid])
            if cost < 1.0 or not math.isfinite(cost):
                return direct()
            insort(tail, cost)
            largest = max(largest, cost)
        bulk = math.fsum([self.bulk, *tail[self.k:], *(-v for v in removed_bulk)])
        drain = est.drain_from_tail(node, tail[:self.k], bulk, switch)
        if not add:
            return drain
        rate = max(0.5, min(node.est_worker_rate, est.predict_worker_rate(node, 1)))
        return max(drain, largest / rate + max(0.0, switch))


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
    savi_switch_stride: int = 4,
) -> list[str]:
    """Order a node's local backlog keeping active checkpoint & same-task blocks contiguous,
    prioritizing high-mean + high-variance (bimodal timeout) tasks first.

    When `interleave_checkpoints=True` (used by `--budget-mode adaptive-savi` multi-checkpoint
    sweeps), emits task-stratified rounds in contiguous `savi_switch_stride`-round bursts per
    checkpoint before switching checkpoints, so SAVI collects comparable rounds early WITHOUT
    thrashing 3B+ VLA weight reloads every single round.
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
        stride = max(1, int(savi_switch_stride))
        per_ck_tasks: dict[str, list[tuple[str, deque[str]]]] = {}
        for ck in ck_order:
            g_buckets = ck_buckets[ck]
            per_ck_tasks[ck] = [
                (g, deque(sorted(g_buckets[g], key=lambda iid: items_by_id[iid].get("ordinal", 0))))
                for g in sorted(
                    g_buckets,
                    key=lambda g: (-estimator.task_priority_score(g, checkpoint_id=ck), g),
                )
            ]
        # Emit stride-batched task-stratified rounds per checkpoint:
        # When a node owns only 1 checkpoint (N >= M partitioned SAVI), this emits pure
        # task-stratified rounds with ZERO checkpoint switches. When a node owns multiple
        # checkpoints (N < M), batching `stride` complete rounds amortizes weight reloads
        # by `stride`x while still advancing all checkpoints' SAVI confidence sequences early.
        while True:
            progressed = False
            for ck in ck_order:
                for _ in range(stride):
                    round_hit = False
                    for _g, q in per_ck_tasks[ck]:
                        if q:
                            ordered.append(q.popleft())
                            round_hit = True
                            progressed = True
                    if not round_hit:
                        break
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


def plan_savi_partitioned(
    item_ids: list[str],
    items_by_id: dict[str, dict[str, Any]],
    nodes: dict[str, NodeState],
    estimator: CostEstimator,
    *,
    now_ts: float | None = None,
    locality_tie_margin: float = 0.02,
    block_size: int = 2,
    savi_switch_stride: int = 4,
) -> dict[str, list[str]]:
    """Checkpoint-Partitioned + Stride-Batched SAVI planner.

    Solves the weight-reload thrashing trap of naive per-round checkpoint interleaving:
    - Case A (N >= M, e.g., 8 GPUs & 4 checkpoints): partitions alive GPUs across the M
      active checkpoints (respecting each node's current `active_checkpoint` to incur ZERO
      spurious reloads) proportionally to remaining work, and schedules stratified task
      rounds inside each checkpoint's dedicated GPU subset. When SAVI prunes a checkpoint,
      freed GPUs are reallocated once to surviving checkpoints.
    - Case B (N < M, e.g., 4 GPUs & 6 checkpoints): maps checkpoints evenly onto GPUs
      (preserving active checkpoints) so each GPU handles only ceil(M/N) checkpoints, and
      batches `savi_switch_stride` complete task-stratified rounds per checkpoint switch.
    """
    alive_ids = sorted(nid for nid, n in nodes.items() if n.is_schedulable())
    assignment: dict[str, list[str]] = {nid: [] for nid in alive_ids}
    if not alive_ids or not item_ids:
        return assignment

    by_ck: dict[str, list[str]] = defaultdict(list)
    for iid in item_ids:
        ck = str(items_by_id[iid].get("checkpoint_id", "default"))
        by_ck[ck].append(iid)

    active_cks = sorted(by_ck.keys())
    if len(active_cks) <= 1:
        plan = plan_cost_aware_lpt(
            item_ids,
            items_by_id,
            nodes,
            estimator,
            now_ts=now_ts,
            locality_tie_margin=locality_tie_margin,
            block_size=block_size,
            interleave_checkpoints=True,
        )
        for nid in alive_ids:
            plan[nid] = order_node_backlog(
                plan[nid],
                items_by_id,
                estimator,
                active_checkpoint=nodes[nid].active_checkpoint,
                interleave_checkpoints=True,
                savi_switch_stride=savi_switch_stride,
            )
        return plan

    ck_work = {
        ck: sum(estimator.item_cost_units(items_by_id[iid]) for iid in by_ck[ck])
        for ck in active_cks
    }

    if len(alive_ids) >= len(active_cks):
        # Case A: Dedicate disjoint GPU subsets to each active checkpoint (zero mid-run reloads!).
        ck_nodes: dict[str, list[str]] = {ck: [] for ck in active_cks}
        unassigned: list[str] = []

        # Step 1: Honor nodes already loaded with an active checkpoint (sticky affinity).
        for nid in alive_ids:
            cur_ck = nodes[nid].active_checkpoint
            if cur_ck in ck_nodes:
                ck_nodes[cur_ck].append(nid)
            else:
                unassigned.append(nid)

        # Step 2: Guarantee at least 1 GPU for every active checkpoint.
        empty_cks = [ck for ck in active_cks if not ck_nodes[ck]]
        for ck in empty_cks:
            if unassigned:
                # Pick fastest unassigned node.
                pick = max(unassigned, key=lambda nid: (nodes[nid].est_pool_rate, nid))
                unassigned.remove(pick)
                ck_nodes[ck].append(pick)
            else:
                # Borrow one node from the checkpoint with the most GPUs (>1).
                donor_ck = max(
                    [c for c in active_cks if len(ck_nodes[c]) > 1],
                    key=lambda c: (len(ck_nodes[c]), -ck_work[c], c),
                )
                pick = min(ck_nodes[donor_ck], key=lambda nid: (nodes[nid].est_pool_rate, nid))
                ck_nodes[donor_ck].remove(pick)
                ck_nodes[ck].append(pick)

        # Step 3: Assign remaining unassigned GPUs to the checkpoint with highest work/rate ratio.
        for nid in sorted(unassigned, key=lambda x: (-nodes[x].est_pool_rate, x)):
            target_ck = max(
                active_cks,
                key=lambda ck: (
                    ck_work[ck] / max(0.5, sum(nodes[x].est_pool_rate for x in ck_nodes[ck])),
                    ck,
                ),
            )
            ck_nodes[target_ck].append(nid)

        # Step 4: If a checkpoint ended up with excess sticky GPUs vs another heavily loaded ck,
        # only rebalance extra GPUs if doing so yields a large (>1.6x) completion-time improvement
        # that outweighs a single checkpoint reload.
        while True:
            est_times = {
                ck: ck_work[ck] / max(0.5, sum(nodes[x].est_pool_rate for x in ck_nodes[ck]))
                for ck in active_cks
            }
            hi_ck = max(active_cks, key=lambda c: est_times[c])
            lo_cands = [c for c in active_cks if c != hi_ck and len(ck_nodes[c]) > 1]
            if not lo_cands:
                break
            lo_ck = min(lo_cands, key=lambda c: est_times[c])
            if est_times[hi_ck] <= 1.65 * est_times[lo_ck] + estimator.est_checkpoint_switch_s:
                break
            move_nid = min(ck_nodes[lo_ck], key=lambda x: (nodes[x].est_pool_rate, x))
            new_lo = ck_work[lo_ck] / max(
                0.5, sum(nodes[x].est_pool_rate for x in ck_nodes[lo_ck] if x != move_nid)
            )
            new_hi = ck_work[hi_ck] / max(
                0.5, sum(nodes[x].est_pool_rate for x in ck_nodes[hi_ck]) + nodes[move_nid].est_pool_rate
            )
            if max(new_lo, new_hi) + estimator.est_checkpoint_switch_s < est_times[hi_ck]:
                ck_nodes[lo_ck].remove(move_nid)
                ck_nodes[hi_ck].append(move_nid)
            else:
                break

        # Step 5: Inside each checkpoint's dedicated GPU subset, plan stratified rounds cleanly!
        for ck in active_cks:
            sub_nodes = {nid: nodes[nid] for nid in ck_nodes[ck]}
            sub_plan = plan_cost_aware_lpt(
                by_ck[ck],
                items_by_id,
                sub_nodes,
                estimator,
                now_ts=now_ts,
                locality_tie_margin=locality_tie_margin,
                block_size=1,
                interleave_checkpoints=True,
            )
            for nid, iids in sub_plan.items():
                assignment[nid].extend(iids)

        for nid in alive_ids:
            assignment[nid] = order_node_backlog(
                assignment[nid],
                items_by_id,
                estimator,
                active_checkpoint=nodes[nid].active_checkpoint,
                interleave_checkpoints=True,
                savi_switch_stride=savi_switch_stride,
            )
        return assignment

    # Case B (N < M): Partition checkpoints onto GPUs to minimize distinct checkpoints per GPU,
    # and run stride-batched stratified rounds per checkpoint.
    node_work: dict[str, float] = {}
    node_cks: dict[str, list[str]] = {nid: [] for nid in alive_ids}
    for nid in alive_ids:
        n = nodes[nid]
        rem_in = (
            sum(estimate_inflight_remaining_units(n, items_by_id, estimator, now_ts))
            if (now_ts is not None and n.leased_items)
            else 0.0
        )
        node_work[nid] = rem_in

    # Assign checkpoints heaviest-first, strongly preferring nodes already holding that checkpoint.
    for ck in sorted(active_cks, key=lambda c: (-ck_work[c], c)):
        c_work = ck_work[ck]
        chosen = min(
            alive_ids,
            key=lambda nid: (
                (node_work[nid] + c_work) / max(0.5, nodes[nid].est_pool_rate)
                + (0.0 if nodes[nid].active_checkpoint == ck else estimator.est_checkpoint_switch_s),
                len(node_cks[nid]),
                nid,
            ),
        )
        node_cks[chosen].append(ck)
        node_work[chosen] += c_work
        assignment[chosen].extend(by_ck[ck])

    for nid in alive_ids:
        assignment[nid] = order_node_backlog(
            assignment[nid],
            items_by_id,
            estimator,
            active_checkpoint=nodes[nid].active_checkpoint,
            interleave_checkpoints=True,
            savi_switch_stride=savi_switch_stride,
        )
    return assignment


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
    # Under severe mid-run drift or elastic VRAM throttling (donor ERT >= 1.8x receiver),
    # allow burst migration (up to 10 block moves in one pass) instead of trickling across intervals.
    move_budget = max(1, int(max_moves))
    for _ in range(max(move_budget, 10)):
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
        severe_skew = recv_ert > 0.0 and (donor_ert / recv_ert) >= 1.8
        if len(moves) >= move_budget and not severe_skew:
            break
        if donor_ert - recv_ert < eff_min_gap:
            break
        if recv_ert > 0.0 and (donor_ert / recv_ert) < imbalance_ratio:
            break

        donor = nodes[donor_id]
        recv = nodes[recv_id]

        donor_view = _DrainSnapshot(donor, items_by_id, estimator, now_ts, max_block_size)
        recv_view = _DrainSnapshot(recv, items_by_id, estimator, now_ts, 0)
        group_tails: dict[tuple[str, str], list[str]] = defaultdict(list)
        for iid in reversed(donor.assigned_backlog):
            it = items_by_id[iid]
            key = (str(it.get("checkpoint_id", "default")), it["group_id"])
            if key not in group_tails and len(group_tails) >= 6:
                continue
            if len(group_tails[key]) < max_block_size:
                group_tails[key].append(iid)
                if len(group_tails) == 6 and all(len(t) == max_block_size for t in group_tails.values()):
                    break

        best: tuple[float, str, list[str]] | None = None
        cur_pair_max = max(donor_ert, recv_ert)
        recv_groups = set(recv.recent_groups) | {
            items_by_id[x]["group_id"] for x in recv.assigned_backlog
        }
        if recv.last_group_id:
            recv_groups.add(recv.last_group_id)

        for (ck, g), tail_ids in group_tails.items():
            # Under checkpoint-partitioned SAVI, avoid mid-run cross-checkpoint moves that would
            # force a 3B+ VLA weight reload on the receiver while it still has work on its own ckpt.
            if interleave_checkpoints and ck != recv.active_checkpoint and recv.assigned_backlog:
                continue
            ck_sw = 0.0 if ck == recv.active_checkpoint else estimator.est_checkpoint_switch_s
            for bsz in range(len(tail_ids), 0, -1):
                blk = tail_ids[:bsz]
                is_local = g in recv_groups
                extra_sw = (0.0 if is_local else eff_sw) + ck_sw
                new_d = donor_view.score(remove=blk)
                new_r = recv_view.score(add=blk, switch=extra_sw)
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

    thief_view = _DrainSnapshot(thief, items_by_id, estimator, now_ts, 0)
    cur_thief_ert = thief_view.score()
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

        if not candidates:
            continue
        victim_view = _DrainSnapshot(victim, items_by_id, estimator, now_ts, 1)
        best_choice: tuple[float, int, str] | None = None
        for iid in candidates:
            it = items_by_id[iid]
            g = it["group_id"]
            ck = str(it.get("checkpoint_id", "default"))
            is_local = g == thief.last_group_id or g in thief.recent_groups
            ck_sw = 0.0 if ck == thief.active_checkpoint else estimator.est_checkpoint_switch_s
            extra_sw = (0.0 if is_local else eff_sw) + ck_sw
            new_thief_ert = thief_view.score(add=[iid], switch=extra_sw)
            new_victim_ert = victim_view.score(remove=[iid])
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
    """Survival-guarded speculative tail backup selector.

    Soundness rule:
    - `off` / `failover_only`: never launches speculative race copies.
    - `seed_coupled` (default): only speculates items marked `deterministic=True`
      by a backend that has verified identical outcomes under replication.
      Legacy raw planner dictionaries without this field retain their old behavior.
      Coordinator items always have an explicit flag, which defaults to false.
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
