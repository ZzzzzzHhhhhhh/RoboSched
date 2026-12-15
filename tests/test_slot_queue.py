"""Exercise live priority bookkeeping and direct replay on synthetic calendars."""
from heapq import heappop, heappush
from random import Random
from types import SimpleNamespace
import unittest

from robosched.core.calendar import Opportunity
from robosched.core.slot_work import slot_ranks, uniform_capacity
from robosched.serving.microbatch import MicroBatchPolicyServer
from robosched.serving.remaining import Continuations, RemainingQueue, audit_order


def drive(jobs, k, slots, mode="slots", caps=None):
    n = len(jobs)
    caps = caps or jobs
    queue = RemainingQueue(mode, n, k if mode == "slots" else 0)
    future = [(0, i, -1) for i in range(min(k, n))]
    used = [0]*n
    started = 0
    replies = []
    for turn in slots:
        while future and future[0][0] <= turn.start:
            _, worker, j = heappop(future)
            if j < 0 or used[j] == jobs[j]:
                if j >= 0:
                    queue.end(worker)
                if started >= n:
                    continue
                j, started = started, started+1
            queue.put(SimpleNamespace(client=worker, item=j,
                                      progress=("x", used[j]+1, caps[j], str(j))))
        for _ in range(min(queue.qsize(), turn.width)):
            req = queue.get()
            used[req.item] += 1
            heappush(future, (turn.reusable, req.client, req.item))
        replies.append(sum(used))
    if sum(used) == sum(jobs):
        for _, worker, _ in future:
            queue.end(worker)
        proof = {str(i): ("x", caps[i], q) for i, q in enumerate(jobs)}
        audit_order(queue.stats(), proof)
    return replies, queue


class TestSlotQueue(unittest.TestCase):
    def test_numerical_credits_never_exclude_work(self):
        fund = Continuations(5, 3)
        for i in [1, 2, 3]:
            fund.start(i)
        with self.assertRaises(ValueError):
            fund.start(4)
        fund.end(3)
        fund.start(4)
        self.assertEqual(fund.live, {1: 1, 2: 2, 4: 1})
        fund.end(2)
        fund.start(5)
        for i in (1, 4, 5):
            fund.end(i)
        self.assertFalse(fund.live or fund.idle)
        with self.assertRaises(ValueError):
            fund.start(6)

    def test_every_deadline_in_equal_job_model(self):
        rng = Random(901)
        for _ in range(360):
            k, n, p = rng.randint(1, 6), rng.randint(1, 12), rng.randint(1, 4)
            slots = []
            end = 0
            for t in sorted(rng.choices(range(15), k=11)):
                end = max(t+rng.randint(1, 4), end)
                slots.append(Opportunity(t, rng.randint(1, 4), end))
            cumulative, _ = drive([p]*n, k, slots)
            for i, value in enumerate(cumulative, 1):
                target = uniform_capacity(n, p, slot_ranks(slots[:i], k)).requests
                self.assertEqual(value, target, (n, p, k, slots[:i]))

    def test_unexpected_lengths_and_borrowing(self):
        slots = [Opportunity(i, 2, i+2) for i in range(40)]
        jobs = [5, 6, 1, 2, 4]
        expected = {str(i): ("x", 8, q) for i, q in enumerate(jobs)}
        for mode in ("caps", "slots", "remaining", "drain"):
            counts, queue = drive(jobs, 3, slots, mode, [8]*5)
            self.assertEqual(counts[-1], sum(jobs))
            result = audit_order(queue.stats(), expected)
            if mode == "slots":
                self.assertGreater(result["transfers"], 0)
                self.assertGreater(result["extended"], 0)
                bad = queue.stats()
                bad["workers"] = 1
                with self.assertRaises(ValueError):
                    audit_order(bad, expected)

    def test_require_the_population_only_for_slot_order(self):
        for mode, k in (("slots", 0), ("slots", -1), ("fifo", 3), ("caps", 2)):
            with self.assertRaises(ValueError):
                MicroBatchPolicyServer(list, socket_path="t", initial_checkpoint="x", episode_count=3,
                                       batch_order=mode, order_workers=k)

