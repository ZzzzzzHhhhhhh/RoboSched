"""Worker-level reuse of a single resident task, with a shared unleased backlog."""

from __future__ import annotations

from collections import Counter, deque
from typing import Any

from .adaptive import Controller
from .horizon import HorizonController

HORIZON_TAILS = ("horizon", "capacity", "occupancy", "openings", "priced", "family")
AFFINITY_TAILS = ("split", "wait", "adaptive", "joint", *HORIZON_TAILS, "staged")


def cache_entries(metadata, key):
    """Explicit suite/group pairs avoid reinterpreting all cached tasks as
    belonging to the last suite. Unknown or malformed hints are ignored.
    """
    if not isinstance(metadata, dict):
        return ()
    if "robosched_env_cache_v2" in metadata:
        rows = metadata["robosched_env_cache_v2"]
        if not (isinstance(rows, list) and 0 < len(rows) <= 128 and all(
                isinstance(row, list) and len(row) == 2
                and all(isinstance(x, str) and x for x in row) for row in rows)):
            return ()
        entries = tuple(map(tuple, rows))
    else:
        names = metadata.get("robosched_env_cache_v1")
        if not (isinstance(names, list) and 0 < len(names) <= 128
                and all(isinstance(g, str) and g for g in names)):
            return ()
        entries = tuple((key[1], g) for g in names)
    return entries if key[1:] in entries and len(set(entries)) == len(entries) else ()


class AffinityQueue:
    """Only call while holding the coordinator lock.

    Each worker owns at most one lease and one hint, the last *completed* task.
    An outstanding item never reserves the rest of its group. Idle workers
    may split the tail if all remaining groups already have an active worker.
    """

    def __init__(self, items: dict[str, dict[str, Any]], *, tail="split"):
        if tail not in AFFINITY_TAILS:
            raise ValueError("affinity tail must be one of " + ", ".join(AFFINITY_TAILS))
        self.tail = tail
        self.controller = (
            Controller(joint=tail == "joint") if tail in ("adaptive", "joint") else None
        )
        if tail in HORIZON_TAILS:
            self.controller = HorizonController(capacity=tail == "capacity", occupancy=tail == "occupancy",
                                                openings=tail == "openings", priced=tail == "priced",
                                                family=tail == "family")
        self.items = items
        self.pending = {}
        self.routes = {}
        self.resident = {}
        # Explicit simulator-only cache hints, never checkpoint or policy state.
        self.sim_cache = {}

    def key(self, item_id):
        item = self.items[item_id]
        return (
            item.get("checkpoint_id", "default"),
            item.get("suite_id", "default"),
            item["group_id"],
        )

    def load(self, ids):
        self.pending.clear()
        for iid in ids:
            self.pending.setdefault(self.key(iid), deque()).append(iid)

    def forget_node(self, node_id):
        if self.controller is not None:
            self.controller.forget(node_id)
        for slot in list(self.resident):
            if slot[0] == node_id:
                del self.resident[slot]
        for slot in list(self.sim_cache):
            if slot[0] == node_id:
                del self.sim_cache[slot]

    def initial_cache(self, node_id, width, rows):
        """Import only validated simulator hints from a drained local session.

        No leases, checkpoint state, costs or outcomes cross the boundary.
        Missing and malformed hints are equivalent to a cold registration.
        """
        if not isinstance(rows, list) or len(rows) != width:
            return 0
        found = 0
        for worker, entries in enumerate(rows):
            if not (isinstance(entries, list) and entries and
                    isinstance(entries[0], list) and len(entries[0]) == 2):
                continue
            hints = cache_entries({"robosched_env_cache_v2": entries}, (None, *entries[0]))
            if hints:
                self.sim_cache[node_id, worker] = hints
                found += 1
        return found

    def reclaim(self, ids):
        for iid in reversed(ids):
            if self.controller is not None:
                self.controller.cold.discard(iid)
            slot = self.routes.pop(iid, None)
            if slot:
                self.resident.pop(slot, None)
                self.sim_cache.pop(slot, None)
            self.pending.setdefault(self.key(iid), deque()).appendleft(iid)

    def prune(self, ids):
        for key, queue in list(self.pending.items()):
            self.pending[key] = deque(iid for iid in queue if iid not in ids)
            if not self.pending[key]:
                del self.pending[key]

    def validate(self, node_id, iid, worker_id):
        if type(worker_id) is not int or self.routes.get(iid) != (node_id, worker_id):
            raise ValueError(f"Affinity completion from unexpected worker for {iid}")

    def complete(self, iid, metadata=None):
        slot = self.routes.pop(iid)
        key = self.key(iid)
        self.resident[slot] = key
        self.sim_cache.pop(slot, None)
        entries = cache_entries(metadata, key)
        if entries:
            self.sim_cache[slot] = entries

    def _match_cached(self, idle, groups, checkpoint):
        """Pick an actual warm task, including on a drained checkpoint change.

        Start with slots having fewer choices. Prefer disjoint tasks on the
        first pass, then allow repeat owners of a large group. A hint cannot
        bypass a lease, modify its checkpoint, or change the task payload.
        """
        choices = {}
        for slot in idle:
            if slot not in self.sim_cache:
                continue
            keys = [(checkpoint, suite, g) for suite, g in self.sim_cache[slot]]
            choices[slot] = [key for key in keys if key in groups]
        covered = set()
        for slot in sorted(choices, key=lambda w: len(choices[w])):
            if choices[slot]:
                key = min(choices[slot], key=lambda k: (k in covered, -len(self.pending[k])))
                self.resident[slot] = key
                covered.add(key)

    def reserve(
        self,
        node_id,
        width,
        want,
        checkpoint,
        *,
        node=None,
        estimator=None,
        now=0.0,
        emit=None,
    ):
        """Return (worker, item, locality) assignments for one checkpoint."""
        if not self.pending or want <= 0:
            return []
        occupied = set(self.routes.values())
        idle = [(node_id, i) for i in range(width) if (node_id, i) not in occupied]
        if not idle:
            return []
        active = Counter(self.key(iid) for iid in self.routes)
        groups = {key for key in self.pending if key[0] == checkpoint}
        if not groups:
            # Avoid swapping out weights under another running worker.
            if len(idle) != width:
                return []
            checkpoint = next(iter(self.pending))[0]
            groups = {key for key in self.pending if key[0] == checkpoint}
        if self.tail == "staged":
            # Barrier baseline. Reuse the same processes and servers but drain
            # each suite completely before admitting the next on this checkpoint.
            running = {k[1] for k in active if k[0] == checkpoint}
            if running:
                groups = {k for k in groups if k[1] in running}
                if not groups:
                    return []
            else:
                first = min(groups, key=lambda k: (self.items[self.pending[k][0]]["ordinal"], k))
                groups = {k for k in groups if k[1] == first[1]}
        if self.sim_cache:
            self._match_cached(idle, groups, checkpoint)
        pairs = []

        def bind(slot, key, reason):
            iid = self.pending[key].popleft()
            if not self.pending[key]:
                del self.pending[key]
                groups.remove(key)
            self.resident.pop(slot, None)
            self.sim_cache.pop(slot, None)
            if self.tail in ("joint", *HORIZON_TAILS) and reason != "hit":
                self.controller.cold.add(iid)
            self.routes[iid] = slot
            active[key] += 1
            pairs.append((slot[1], iid, reason))

        # Bound coordinator lock time for large manifests. Use the existing
        # linear-time rule outside the planning window and learn throughout.
        if (self.tail in HORIZON_TAILS and node is not None and estimator is not None
                and width <= 64 and len(groups) <= 128):
            self.controller.dispatch(
                self, node, estimator, now, idle, groups, want, bind, emit
            )
            return pairs
        if (
            self.controller is not None
            and self.tail not in HORIZON_TAILS
            and node is not None
            and estimator is not None
            and width <= (32 if self.tail == "joint" else 16)
            # No demand trace exists at the cold start. Use the cheap
            # balanced split rule until an observation is available.
            and (self.tail != "joint" or bool(self.controller.batches[node_id].samples))
            and sum(len(self.pending[k]) for k in groups) <= 64
        ):
            self.controller.dispatch(
                self, node, estimator, now, idle, groups, want, bind, emit
            )
            return pairs

        # Match the whole idle set first. A cold slot must never take the last
        # item of a task that could have been served by another idle warm slot.
        cold = []
        for slot in idle:
            key = self.resident.get(slot)
            if key in groups:
                bind(slot, key, "hit")
                if len(pairs) == want:
                    return pairs
            else:
                cold.append(slot)

        if self.tail == "wait":
            # Preserve ownership across the interval between an acknowledged
            # completion and the owner's next pull. Drain and failure release it.
            groups.difference_update(active)
            groups.difference_update(self.resident.values())

        # Keep busy tasks on their owners while untouched work exists. When
        # splitting becomes necessary, favor the least replicated group, then
        # the largest backlog, then original manifest order.
        for slot in cold:
            if not groups or len(pairs) == want:
                break
            key = min(
                groups,
                key=lambda k: (
                    active[k],
                    -len(self.pending[k]),
                    self.items[self.pending[k][0]]["ordinal"],
                    self.pending[k][0],
                ),
            )
            bind(slot, key, "split" if active[key] else "cold")
            if self.tail == "wait":
                groups.discard(key)
        return pairs
