"""Order ready requests in a finite sweep without changing the stopping rule.

The median is fixed at the first request of an episode. An empty group
uses the horizon. A forecast that is exhausted stays eligible at priority
zero. Each choice is logged so the run can be audited without the model.
"""
from __future__ import annotations

import queue
from collections import defaultdict
from statistics import median_low

from robosched.core.calendar import remaining


class RemainingQueue(queue.Queue):
    """Queue for a fixed checkpoint and a declared number of episodes.

    A socket has at most one unresolved request. Queue's mutex serializes
    admission, selection and episode closure, including lookahead reservations.
    One-based indices refer to the episode list. A positive event is an
    arrival, a negative event is a service choice. Zero plus a positive
    index is the completion observed by the server.
    """

    def __init__(self, order, episodes):
        if order not in ("remaining", "drain") or type(episodes) is not int or episodes <= 0:
            raise ValueError("Expected a finite sweep and a valid remaining-work rule")
        super().__init__()
        self.order = order
        self.total = episodes
        self.active = {}
        self.episodes = []
        self.events = []
        self.history = defaultdict(list)
        self.ids = set()
        self.aborted = 0

    def _put(self, request):
        if request is None:
            # The shutdown signal is never assigned a rank.
            self.queue.append(None)
            return
        turn = request.progress
        if not isinstance(turn, (list, tuple)) or len(turn) != 4:
            raise ValueError("Missing group, request index, horizon or episode identifier")
        group, index, cap, uid = turn
        if (not isinstance(group, str) or not group or not isinstance(uid, str) or not uid
                or type(index) is not int or type(cap) is not int or not 1 <= index <= cap):
            raise ValueError("Invalid episode progress")
        client = request.client
        if index == 1:
            if client in self.active or uid in self.ids or len(self.episodes) >= self.total:
                raise ValueError("Duplicate or unexpected episode")
            past = self.history[group, cap]
            estimate = median_low(past) if past else cap
            self.episodes.append([uid, group, cap, estimate, 0])
            self.active[client] = len(self.episodes)
            self.ids.add(uid)
        pos = self.active.get(client)
        if not pos:
            raise ValueError("Episode must start at one")
        row = self.episodes[pos-1]
        if row[:3] != [uid, group, cap] or row[4] != index-1:
            raise ValueError("Changed or nonconsecutive episode")
        row[4] += 1
        self.events.append(pos)
        self.queue.append(request)

    def _get(self):
        if self.queue[0] is None:
            return self.queue.popleft()

        def priority(item):
            if item is None:
                return -1
            row = self.episodes[self.active[item.client]-1]
            return remaining(row[3], row[4]-1)

        if len(self.queue) == 1 or (self.order == "drain" and len(self.episodes) < self.total):
            request = self.queue.popleft()
        else:
            # Queues are bounded by worker count. Equal priority is FIFO.
            idx, request = max(enumerate(self.queue), key=lambda pair: priority(pair[1]))
            del self.queue[idx]
        self.events.append(-self.active[request.client])
        return request

    def end(self, client, *, disconnected=False):
        with self.mutex:
            pos = self.active.pop(client, None)
            if disconnected:
                self.aborted += int(pos is not None)
                return
            if pos is None:
                raise ValueError("Unexpected episode end")
            _, group, cap, _, queries = self.episodes[pos-1]
            self.history[group, cap].append(queries)
            self.events.extend([0, pos])

    def stats(self):
        with self.mutex:
            return dict(order=self.order, total=self.total, active=len(self.active), aborted=self.aborted,
                        episodes=[row.copy() for row in self.episodes], events=self.events.copy())


def audit_order(data, expected):
    """Recompute every priority in the observed order. Reject missing episodes.

    expected maps item identifiers to (group, horizon in calls, actual calls).
    """
    episodes = data["episodes"]
    order = data["order"]
    if (order not in ("remaining", "drain") or data["active"] or data["aborted"]
            or not 0 < data["total"] == len(episodes) == len(expected)):
        raise ValueError("Incomplete episode order")
    ids = set()
    for uid, group, cap, estimate, count in episodes:
        if (uid in ids or expected.get(uid) != (group, cap, count)
                or not all(type(x) is int and 1 <= x <= cap for x in (cap, count, estimate))):
            raise ValueError("Episode identity or length mismatch")
        ids.add(uid)
    history = defaultdict(list)
    seen = defaultdict(int)
    done = set()
    pending = []
    started = decisions = contested = promoted = trained = error = under = peak = 0
    stream = iter(data["events"])
    for code in stream:
        ending = code == 0
        i = next(stream, None) if ending else code
        if (type(code) is not int or type(i) is not int
                or not 1 <= abs(i) <= len(episodes) or abs(i) in done):
            raise ValueError("Invalid event")
        if i < 0:
            if ending or not pending:
                raise ValueError("Invalid service event")
            ranked = order == "remaining" or started == len(episodes)
            # Independent replay, including the stable tie break.
            pick = max(pending, key=lambda j: max(0, episodes[j-1][3]-seen[j]+1)) if ranked else pending[0]
            if pick != -i:
                raise ValueError("Selected a request out of order")
            promoted += int(pick != pending[0])
            contested += int(ranked and len(pending) > 1)
            decisions += 1
            pending.remove(pick)
            continue
        _, group, cap, predicted, actual = episodes[i-1]
        if i in pending:
            raise ValueError("Two outstanding requests for the same episode")
        if ending:
            if seen[i] != actual:
                raise ValueError("Incorrect episode end")
            done.add(i)
            history[group, cap].append(actual)
            continue
        if not seen[i]:
            past = sorted(history[group, cap])
            if i != started + 1 or predicted != (past[(len(past)-1)//2] if past else cap):
                raise ValueError("Prediction used an incorrect history")
            started += 1
            trained += int(bool(past))
            error += abs(predicted-actual)
            under += max(0, actual-predicted)
        seen[i] += 1
        pending.append(i)
        peak = max(peak, len(pending))
    if started != len(done) or started != len(episodes) or pending:
        raise ValueError("Unclosed service order")
    return dict(episodes=started, decisions=decisions, contested=contested, promoted=promoted,
                trained=trained, absolute_error=error, under=under, peak=peak)
