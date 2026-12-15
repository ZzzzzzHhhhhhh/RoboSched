import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj

from robosched.serving.microbatch import (
    CycleWindow, PeriodWindow, ServiceWindow, MicroBatchPolicyServer, MicroBatchPolicyClient,
)


def pending(key, arrival, episode="trial"):
    return Obj(client=key, obs=dict(episode_key=episode), arrived=arrival)


class PeriodWindowTest(unittest.TestCase):
    def window(self, count, gap=.2, cap=1.0):
        w = PeriodWindow(8, cap)
        w.services.extend([1.0, 1.0])
        w.gaps.extend([gap] * 12)
        w.gap_samples = 12
        w.service_s = 1.0
        w.replies = {i: (12., "trial", gap) for i in range(count)}
        return w

    def test_population_changes_the_best_period(self):
        batch = [pending(i, 11.) for i in range(4)]
        w = self.window(12)
        end = w.deadline(batch, 12., .07)
        self.assertAlmostEqual(end, 12.23)
        self.assertEqual(w.deadline(batch, 12., .07), end)
        self.assertEqual((w.short, w.long, w.extended), (1, 0, 1))
        w.observe([pending(i, 12.2) for i in range(8)], 12.2, 13.2)
        self.assertEqual(w.joined, 1)
        w = self.window(14)
        self.assertLessEqual(w.deadline(batch, 12., .07), 12.)
        self.assertEqual((w.short, w.long, w.extended), (0, 1, 0))
        self.assertLessEqual(self.window(12, cap=.1).deadline(batch, 12., .07), 12.)

    def test_more_than_one_service_of_return_and_departure(self):
        w = self.window(13, gap=1.3)
        batch = [pending(i, 12.) for i in range(4)]
        self.assertGreater(w.deadline(batch, 13., .07), 13.)
        self.assertEqual(w.target, 5)
        w.forget(12)
        self.assertLessEqual(w.deadline(batch, 13., .07), 13.)

    def test_incompatible_modes_and_episode_end(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "period.sock"
            for args in [dict(service_wait=True), dict(cycle_wait_ms=15), dict(sim_slots=1),
                         dict(period_wait_ms=float("nan")), dict(adaptive_wait=False)]:
                kw = dict(adaptive_wait=True, period_wait_ms=500)
                with self.assertRaises(ValueError):
                    MicroBatchPolicyServer(list, socket_path=path, **{**kw, **args})
            srv = MicroBatchPolicyServer(lambda batch: [0] * len(batch), socket_path=path,
                                         adaptive_wait=True, period_wait_ms=200)
            srv.start()
            try:
                with MicroBatchPolicyClient(path) as client:
                    client.act(dict(episode_key="trial"), audit_exchange=True)
                    client.end_episode()
                stat = srv.stats()
                self.assertEqual((stat["cycle_ends"], stat["period_may_wait"]), (1, 0))
            finally:
                srv.stop()


class CycleWindowTest(unittest.TestCase):
    def prepared(self, count=5, gap=0.25):
        w = CycleWindow(8, 0.8)
        w.observe([pending(i, 0.0) for i in range(count)], 0, 0.9)
        begin = 0.9 + gap
        w.observe([pending(i, begin) for i in range(count)], begin, begin + 0.9)
        return w, begin + 0.9

    def test_repair_alternating_partial_batches_after_queue_delay(self):
        w, now = self.prepared()
        old = [pending(i, now-0.55) for i in range(2)]
        end = w.deadline(old, now, 0.07)
        self.assertGreater(end, now + 0.25)
        self.assertLessEqual(end, now + 0.8)
        self.assertEqual(w.deadline(old, now, 0.07), end)
        batch = old + [pending(i, now+0.25) for i in range(2, 5)]
        self.assertLessEqual(w.deadline(batch, now, 0.07), now+0.25)
        w.observe(batch, now+0.25, now+1.15)
        self.assertEqual((w.extended, w.joined), (1, 1))

    def test_no_whole_call_no_extension(self):
        w, now = self.prepared(8)
        # Three waiting and eight recent replies already fit in two calls.
        self.assertLessEqual(w.deadline([pending(i, now-0.5) for i in range(8,11)], now, 0.07), now)
        # Two waiting, eight replies and an extra delayed client require three.
        w.replies[10] = (now, "trial", 0.25)
        self.assertGreater(w.deadline([pending(i, now-0.5) for i in range(8,10)], now, 0.07), now)

    def test_no_extension_with_stale_clients_or_slow_releases(self):
        w, now = self.prepared()
        for i in range(1,5):
            w.forget(i)
        self.assertLessEqual(w.deadline([pending(0, now-0.5)], now, 0.07), now)
        for gap in (0.25, 1.2):
            w, now = self.prepared(gap=gap)
            previous = [pending(0, now-0.5)]
            self.assertLessEqual(w.deadline(previous, now+5.0, 0.07), now+5.0)
            if gap > 0.9:
                self.assertLessEqual(w.deadline(previous, now, 0.07), now)
            w.extra_s = 0.1
            self.assertLessEqual(w.deadline(previous, now, 0.07), now)

    def test_incompatible_waits_and_disconnect(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "cycle.sock"
            for flags in [dict(adaptive_wait=False), dict(service_wait=True), dict(bucket_key_fn=str)]:
                options = dict(adaptive_wait=True)
                options.update(flags)
                with self.assertRaises(ValueError):
                    MicroBatchPolicyServer(list, socket_path=path, cycle_wait_ms=125, **options)
            for cap in (float("inf"), float("nan"), -1, 5001):
                with self.assertRaises(ValueError):
                    MicroBatchPolicyServer(list, socket_path=path, adaptive_wait=True, cycle_wait_ms=cap)
            srv = MicroBatchPolicyServer(lambda batch: [r["x"] for r in batch], socket_path=path,
                                          adaptive_wait=True, cycle_wait_ms=200, record_timing=True)
            srv.start()
            try:
                with MicroBatchPolicyClient(path) as client:
                    for i in range(2):
                        self.assertEqual(client.act({"x": i, "episode_key": str(i)})["action"], i)
                        client.end_episode()
                stats = srv.stats()
                self.assertEqual((stats["cycle_ends"], stats["gap_samples"]), (2, 0))
            finally:
                srv.stop()


class ServiceWindowTest(unittest.TestCase):
    def window(self, gap=0.1):
        w = ServiceWindow(8)
        w.observe([pending(k, 0) for k in range(9)], 0, 0.16)
        w.observe([pending(k, 0.16 + gap) for k in range(9)], 0.16 + gap, 0.32 + gap)
        return w

    def test_short_wait_for_likely_peers_is_worth_the_service_share(self):
        w = self.window()
        now = 0.51
        end = w.deadline([pending(0, now)], now, 0.070)
        self.assertGreaterEqual(end, 0.52 - 1e-8)
        self.assertLessEqual(end, 0.58)

    def test_no_delay_for_single_late_or_absent_peers(self):
        w = self.window()
        for now in (0.42, 0.80):
            self.assertEqual(w.deadline([pending(0, now)], now, 0.07), now)
        self.assertEqual(w.deadline([pending(i, 0.51) for i in range(8)], 0.51, 0.07), 0.51)

    def test_oldest_bound_includes_prior_queue_time(self):
        w = self.window()
        self.assertLessEqual(w.deadline([pending(0, 0.420)], 0.51, 0.070), 0.49 + 1e-9)

    def test_unrelated_episodes_do_not_add_return_samples(self):
        w = self.window()
        w.observe([pending(0, 0.61, episode="next")], 0.61, 0.8)
        self.assertEqual(w.gap_samples, 9)

    def test_request_and_clock_accounting_in_process(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.sock"
            with self.assertRaises(ValueError):
                MicroBatchPolicyServer(list, socket_path=path, service_wait=True)
            server = MicroBatchPolicyServer(lambda batch: [r["x"] for r in batch],
                                             socket_path=path, adaptive_wait=True,
                                             service_wait=True, record_timing=True)
            server.start()
            try:
                with MicroBatchPolicyClient(path) as client:
                    self.assertEqual(client.act({"x": 5})["action"], 5)
                stats = server.stats()
                self.assertTrue(stats["service_wait"])
                [(arrival, opened, start, finish, size)] = stats["batch_timing"]
                self.assertTrue(arrival <= opened <= start <= finish)
                self.assertEqual(size, 1)
            finally:
                server.stop()
