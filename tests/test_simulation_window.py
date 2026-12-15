import itertools
import math
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from robosched.serving.microbatch import MicroBatchPolicyClient, MicroBatchPolicyServer
from robosched.serving.turns import SimulationWindow, guarded_first


def complete(order):
    clock = bound = 0
    for p, q in order:
        clock += p
        bound = max(bound, clock + q)
    return bound


def request(client):
    return SimpleNamespace(client=client, response={}, event=threading.Event())


class TestTurnOrdering(unittest.TestCase):
    def test_guarded_first_against_all_permutations(self):
        # Include equal tails and orders where the shortest head would
        # postpone the longest chain by more than the permitted budget.
        choices = [(1, 0), (3, 0), (2, 4), (1, 4), (3, 9)]
        for n in range(1, 6):
            for jobs in itertools.combinations_with_replacement(choices, n):
                by_first = [min(complete((j,) + rest) for rest in itertools.permutations(
                    jobs[:i] + jobs[i+1:])) for i, j in enumerate(jobs)]
                for slack in (0, 1, 2, 5):
                    idx = guarded_first(jobs, slack)
                    limit = min(by_first) + slack
                    self.assertLessEqual(by_first[idx], limit)
                    self.assertEqual(jobs[idx][0], min(p for (p, _), t in zip(jobs, by_first)
                                                       if t <= limit))
        self.assertEqual(guarded_first([(1, 0), (3, 5)], 0.0), 1)
        self.assertEqual(guarded_first([(1, 0), (3, 5)], 1.0), 0)
        for invalid in [[], [(0, 1)], [(1, -2)], [(1, math.nan)], [(math.inf, 1)]]:
            with self.assertRaises(ValueError):
                guarded_first(invalid, 0.0)
        for invalid in [-1.0, math.nan, math.inf]:
            with self.assertRaises(ValueError):
                guarded_first([(1, 0)], invalid)

    def test_accounting_and_disconnect(self):
        now = [0.0]
        w = SimulationWindow(1, "fcfs", 3, clock=lambda: now[0])
        a, b, c = [request(object()) for _ in range(3)]
        for r in [a, b, c]:
            w.arrive(r.client, ["group", 1, 3])
        now[0] = 0.125
        w.complete_batch([a, b, c], 0.125)
        self.assertTrue(a.event.is_set())
        self.assertFalse(b.event.is_set())
        now[0] += 0.25
        w.arrive(a.client, ["group", 2, 3])
        self.assertTrue(b.event.is_set())
        self.assertEqual(b.response["sim_wait_s"], 0.25)
        w.end(b.client, disconnected=True)
        self.assertTrue(c.event.is_set())
        a2 = request(a.client)
        w.complete_batch([a2], 0.2)
        self.assertFalse(a2.event.is_set())
        now[0] += 0.125
        w.end(c.client)
        self.assertTrue(a2.event.is_set())
        w.end(a.client)
        w.end(a.client, disconnected=True)
        info = w.stats()
        self.assertEqual(info["grant_peak"], 1)
        self.assertEqual(info["grants"], 4)
        self.assertEqual(info["queued"], 3)
        self.assertEqual(info["ended"], 2)
        self.assertEqual(info["abandoned"], 1)
        self.assertEqual(info["wait_s"], 0.625)
        self.assertEqual(info["active"], 0)
        self.assertEqual(info["simulated_s"], 0.375)

    def test_priorities_and_age_guard(self):
        for order in ("caas", "tail"):
            now = [0.0]
            w = SimulationWindow(1, order, 2, clock=lambda: now[0])
            a, b = request(object()), request(object())
            w.arrive(a.client, ["tiny", 1, 1])
            w.arrive(b.client, ["long", 1, 65])
            w.complete_batch([b], 0.20)
            now[0] += 0.25
            w.arrive(b.client, ["long", 2, 65])
            b2 = request(b.client)
            w.complete_batch([a, b2], 0.20)
            self.assertTrue(b2.event.is_set())
            self.assertFalse(a.event.is_set())
            self.assertGreater(w.stats()["reordered"], 0)
            w.end(b.client)
            w.end(a.client)
            self.assertEqual(w.stats()["ended"], 2)

            w = SimulationWindow(1, order, 3, clock=lambda: now[0])
            active, old, new = [request(object()) for _ in range(3)]
            for r in [active, old, new]:
                w.arrive(r.client, ["group", 1, 65 if r is new else 1])
            w.complete_batch([active], 0.20)
            w.complete_batch([old], 0.20)
            now[0] += 31
            w.complete_batch([new], 0.20)
            w.end(active.client)
            self.assertTrue(old.event.is_set())
            self.assertFalse(new.event.is_set())
            self.assertEqual(w.stats()["oldest"], int(order == "tail"))
            w.close()
            self.assertTrue(new.event.is_set())
            self.assertTrue(new.error)

    def test_invalid_metadata(self):
        gate = SimulationWindow(1, "fcfs", 8)
        for bad in [None, [1], ["", 1, 2], ["g", 1, 0], ["g", 2, 3], ["g", True, 4]]:
            with self.assertRaises(ValueError):
                gate.arrive(1, bad)
        gate.arrive(1, ["g", 1, 4])
        gate.complete_batch([request(1)], 0.125)
        for bad in [["wrong", 2, 4], ["g", 1, 4], ["g", 2, 5]]:
            with self.assertRaises(ValueError):
                gate.arrive(1, bad)
        gate.end(1)
        with self.assertRaises(ValueError):
            gate.end(1)
        gate.close()
        with self.assertRaises(ValueError):
            gate.arrive(1, ["g", 1, 3])

    def test_real_queue_across_episodes(self):
        for mode in ("fcfs", "caas", "tail"):
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "q"
                def predict(rows):
                    self.assertTrue(all(set(r) == {"x"} for r in rows))
                    return [r["x"] for r in rows]
                server = MicroBatchPolicyServer(predict, socket_path=path, max_batch_size=4,
                                                max_wait_ms=2, sim_slots=2, sim_order=mode)
                server.start()
                try:
                    barrier = threading.Barrier(7, timeout=3)
                    def exercise(i):
                        with MicroBatchPolicyClient(path, timeout_s=5) as client:
                            barrier.wait()
                            for d in (4, 2, 5):
                                for turn in range(d):
                                    key = [i, d, turn]
                                    answer = client.act({"x": key}, sim_turn=(str(d), turn+1, d))
                                    self.assertEqual(answer["action"], key)
                                    self.assertGreaterEqual(answer["sim_wait_s"], 0)
                                client.end_episode()
                    with ThreadPoolExecutor(7) as pool:
                        list(pool.map(exercise, range(7)))
                    with MicroBatchPolicyClient(path, timeout_s=3) as client:
                        with self.assertRaisesRegex(RuntimeError, "invalid simulation turn"):
                            client.act({"x": "bad"})
                finally:
                    server.stop()
                out = server.stats()
                s = out["simulation_window"]
                self.assertEqual(s["grants"], out["requests"])
                self.assertEqual(s["grants"], 77)
                self.assertEqual(s["ended"], 21)
                self.assertEqual(s["grant_peak"], 2)
                self.assertEqual(s["abandoned"], 0)
                self.assertEqual(s["pending"] + s["running"] + s["active"], 0)

    def test_validation(self):
        for extra in [dict(sim_slots=-1), dict(sim_order="tail"), dict(sim_slots=1, sim_order="bad"),
                      dict(sim_slots=1, cycle_wait_ms=10, adaptive_wait=True),
                      dict(sim_slots=1, bucket_key_fn=str)]:
            with self.assertRaises(ValueError):
                MicroBatchPolicyServer(list, socket_path="unused", **extra)
